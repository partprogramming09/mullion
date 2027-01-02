// contract: a pipeline statistics query's PSInvocations counts the pixel shader runs of its draws, whichever way
// Mullion counts them: with a pipeline whose pixel shader keeps every sample it runs for and writes nothing else, and
// with one that may discard; with both in one query; beside an occlusion query that covers more or fewer of the same
// draws, or ends between two of them; with another query ending between two of them; over more draws than one Metal
// pass counts; past 2^32 runs; skipped by a predicate; and on a second execution of the same list. A pixel a nearer one
// already hides may or may not run the shader, as depth can be tested before it (D3D11.3 20.4.7). sources:
// https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm
#include "d3d12_test.hpp"

static const char hlsl[] = R"hlsl(
cbuffer Depth : register(b0) { float z; };
float4 vs(uint id : SV_VertexID) : SV_Position {
  const float2 corners[] = {float2(-1, 1), float2(1, 1), float2(-1, -1), float2(-1, -1), float2(1, 1), float2(1, -1)};
  return float4(corners[id % 6], z, 1);
}
uint ps() : SV_Target { return 1; }
// never discards here, but may: its runs are not the samples that pass, so the shader counts them itself
uint ps_discard(float4 position : SV_Position) : SV_Target {
  if (position.x < 0)
    discard;
  return 2;
}
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }
  step("%s: compile the shaders", compiler.dxc ? "dxil" : "dxbc");
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps"),
       ps_discard = compiler.compile(hlsl, "ps_discard", "ps");
  if (vs.empty() || ps.empty() || ps_discard.empty()) {
    printf("failed: HLSL did not compile\n");
    return 1;
  }
  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  enum {
    Visible,
    Hidden,
    Discard,
    Mixed,
    Occluded,
    Many,
    Inner,
    Empty,
    Predicated,
    Outer,
    Nested,
    AfterOcclusion,
    Wide,
    Queries
  };
  D3D12_QUERY_HEAP_DESC stats_desc{D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Queries};
  D3D12_QUERY_HEAP_DESC occlusion_desc{D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2};
  ComPtr<ID3D12QueryHeap> stats, occlusion;
  CHECK(device->CreateQueryHeap(&stats_desc, IID_PPV_ARGS(&stats)));
  CHECK(device->CreateQueryHeap(&occlusion_desc, IID_PPV_ARGS(&occlusion)));
  const UINT64 stride = sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS);
  const UINT64 samples_offset = Queries * stride;
  auto results =
      buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, samples_offset + sizeof(UINT64), D3D12_RESOURCE_STATE_COPY_DEST);
  // 64 zero bits: EQUAL_ZERO predication skips what follows it
  auto predicate = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sizeof(UINT64), D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!expect(results && predicate, "buffers could not be made"))
    return verdict();
  void *zero;
  CHECK(predicate->Map(0, nullptr, &zero));
  memset(zero, 0, sizeof(UINT64));
  D3D12_ROOT_PARAMETER parameter{D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS};
  parameter.Constants = {0, 0, 1};
  auto root = root_signature(device.Get(), {1, &parameter});
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{root.Get(), bytecode(vs), bytecode(ps)};
  desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  desc.SampleMask = ~0u;
  desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  desc.RasterizerState.DepthClipEnable = TRUE;
  desc.DepthStencilState.DepthEnable = TRUE;
  desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
  desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.NumRenderTargets = 1;
  desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
  desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
  desc.SampleDesc = {1, 0};
  ComPtr<ID3D12PipelineState> pso, discard_pso;
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pso)));
  desc.PS = bytecode(ps_discard);
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&discard_pso)));
  const UINT width = 64, height = 64, many = 5000, inner_begin = 100, inner_end = 4500;
  D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC texture{
      D3D12_RESOURCE_DIMENSION_TEXTURE2D,
      0,
      width,
      height,
      1,
      1,
      DXGI_FORMAT_R32_UINT,
      {1, 0},
      D3D12_TEXTURE_LAYOUT_UNKNOWN,
      D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
  };
  ComPtr<ID3D12Resource> target, depth;
  CHECK(device->CreateCommittedResource(
      &heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&target)
  ));
  texture.Format = DXGI_FORMAT_D32_FLOAT;
  texture.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  CHECK(device->CreateCommittedResource(
      &heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr, IID_PPV_ARGS(&depth)
  ));
  D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2}, dsv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2};
  ComPtr<ID3D12DescriptorHeap> rtvs, dsvs;
  CHECK(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtvs)));
  CHECK(device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsvs)));
  auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
  auto dsv = dsvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(target.Get(), nullptr, rtv);
  device->CreateDepthStencilView(depth.Get(), nullptr, dsv);
  // enough full draws of a large target to pass the 32 bits one counter of Metal's holds
  const UINT side = 4096, wide = 260;
  ComPtr<ID3D12Resource> large, large_depth;
  texture.Width = texture.Height = side;
  CHECK(device->CreateCommittedResource(
      &heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr, IID_PPV_ARGS(&large_depth)
  ));
  texture.Format = DXGI_FORMAT_R32_UINT;
  texture.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  CHECK(device->CreateCommittedResource(
      &heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&large)
  ));
  auto large_rtv = rtv;
  auto large_dsv = dsv;
  large_rtv.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  large_dsv.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
  device->CreateRenderTargetView(large.Get(), nullptr, large_rtv);
  device->CreateDepthStencilView(large_depth.Get(), nullptr, large_dsv);
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), pso.Get(), IID_PPV_ARGS(&list)));
  D3D12_VIEWPORT viewport{0, 0, float(width), float(height), 0, 1};
  D3D12_RECT scissor{0, 0, LONG(width), LONG(height)}, pixel{0, 0, 1, 1};
  list->SetGraphicsRootSignature(root.Get());
  list->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
  list->RSSetViewports(1, &viewport);
  list->RSSetScissorRects(1, &scissor);
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  auto begin = [&](UINT q) { list->BeginQuery(stats.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, q); };
  auto end = [&](UINT q) { list->EndQuery(stats.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, q); };
  auto clear = [&] { list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr); };
  auto draw = [&](float z) {
    UINT bits;
    memcpy(&bits, &z, sizeof(bits));
    list->SetGraphicsRoot32BitConstant(0, bits, 0);
    list->DrawInstanced(6, 1, 0, 0);
  };
  step("record the queries");
  clear();
  begin(Visible);
  for (int i = 0; i < 3; i++)
    draw(0.5f);
  end(Visible);
  // a clear in the middle of a query starts a new pass, whose draws change no state: another query ends between them
  begin(Outer);
  begin(Nested);
  draw(0.5f);
  clear();
  draw(0.5f);
  list->DrawInstanced(6, 1, 0, 0);
  end(Nested);
  list->DrawInstanced(6, 1, 0, 0);
  end(Outer);
  begin(AfterOcclusion);
  list->BeginQuery(occlusion.Get(), D3D12_QUERY_TYPE_OCCLUSION, 1);
  draw(0.5f);
  clear();
  draw(0.5f);
  list->DrawInstanced(6, 1, 0, 0);
  list->EndQuery(occlusion.Get(), D3D12_QUERY_TYPE_OCCLUSION, 1);
  list->DrawInstanced(6, 1, 0, 0);
  end(AfterOcclusion);
  clear();
  begin(Hidden);
  draw(0.25f);
  draw(0.75f);
  end(Hidden);
  clear();
  list->SetPipelineState(discard_pso.Get());
  begin(Discard);
  draw(0.5f);
  end(Discard);
  begin(Mixed);
  list->SetPipelineState(pso.Get());
  draw(0.5f);
  list->SetPipelineState(discard_pso.Get());
  draw(0.5f);
  list->SetPipelineState(pso.Get());
  draw(0.5f);
  end(Mixed);
  list->BeginQuery(occlusion.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0);
  draw(0.5f);
  begin(Occluded);
  draw(0.5f);
  end(Occluded);
  draw(0.5f);
  list->EndQuery(occlusion.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0);
  list->RSSetScissorRects(1, &pixel);
  begin(Many);
  for (UINT i = 0; i < many; i++) {
    if (i == inner_begin)
      begin(Inner);
    if (i == inner_end)
      end(Inner);
    draw(0.5f);
  }
  end(Many);
  list->RSSetScissorRects(1, &scissor);
  begin(Empty);
  end(Empty);
  begin(Predicated);
  list->SetPredication(predicate.Get(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
  draw(0.5f);
  list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
  draw(0.5f);
  end(Predicated);
  D3D12_VIEWPORT large_viewport{0, 0, float(side), float(side), 0, 1};
  D3D12_RECT large_scissor{0, 0, LONG(side), LONG(side)};
  list->OMSetRenderTargets(1, &large_rtv, FALSE, &large_dsv);
  list->RSSetViewports(1, &large_viewport);
  list->RSSetScissorRects(1, &large_scissor);
  list->ClearDepthStencilView(large_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
  begin(Wide);
  for (UINT i = 0; i < wide; i++)
    draw(0.5f);
  end(Wide);
  list->ResolveQueryData(stats.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, Queries, results.Get(), 0);
  list->ResolveQueryData(occlusion.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0, 1, results.Get(), samples_offset);
  CHECK(list->Close());

  const UINT64 full = UINT64(width) * height;
  const UINT64 least[Queries] = {
      3 * full,
      full,
      full,
      3 * full,
      full,
      many,
      inner_end - inner_begin,
      0,
      full,
      4 * full,
      3 * full,
      4 * full,
      UINT64(wide) * side * side
  };
  for (UINT run = 0; run < 2; run++) {
    step("execution %u: every query's pixel shader runs", run);
    CHECK(forget(results.Get()));
    CHECK(execute(device.Get(), queue.Get(), list.Get()));
    const unsigned char *bytes;
    CHECK(results->Map(0, nullptr, (void **)&bytes));
    for (UINT q = 0; q < Queries; q++) {
      D3D12_QUERY_DATA_PIPELINE_STATISTICS got;
      memcpy(&got, bytes + q * stride, sizeof(got));
      // the hidden quad may run the shader or not
      const UINT64 most = q == Hidden ? 2 * full : least[q];
      printf("query %u: %llu pixel shader runs\n", q, got.PSInvocations);
      expect(
          got.PSInvocations >= least[q] && got.PSInvocations <= most,
          "run %u, query %u: %llu pixel shader runs, want %llu to %llu", run, q, got.PSInvocations, least[q], most
      );
    }
    UINT64 samples;
    memcpy(&samples, bytes + samples_offset, sizeof(samples));
    expect(samples == 3 * full, "run %u: the occlusion query counted %llu samples, want %llu", run, samples, 3 * full);
    results->Unmap(0, nullptr);
  }
  return verdict();
}
