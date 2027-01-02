// contract: GPU memory pooled for ExecuteIndirect is given back once the allocators that used it are gone and idle.
// DXGI's CurrentUsage is the "current video memory usage, in bytes" (DXGI_QUERY_VIDEO_MEMORY_INFO). Mullion pools
// Metal indirect command buffers across allocators so active frames reuse them without recreating them
// (dttdrv/mullion#32), but buffers that sit unused past the pool's idle window (memory::kTexturePoolAge, 2 s) must be
// released rather than kept for the life of the device.
// 16 allocators each record an ExecuteIndirect with MaxCommandCount = 8192 (128K commands in all, under the pool's
// 256K cap) and a count buffer of 1, run and are released. after waiting past the idle window and submitting an empty
// list, CurrentUsage must drop by at least three quarters of what the burst added; a fresh ExecuteIndirect before and
// after the drain must still write its expected words.
#include "d3d12_test.hpp"
#include <dxgi1_4.h>
#include <vector>

static const char hlsl[] = R"hlsl(
cbuffer Command : register(b0) { uint n; };
RWByteAddressBuffer words : register(u0);
[numthreads(1, 1, 1)] void cs() { words.InterlockedAdd(n * 4, n + 1); }
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler))
    return 77;
  auto cs = compiler.compile(hlsl, "cs", "cs");
  if (!expect(!cs.empty(), "the shader does not compile"))
    return verdict();

  ComPtr<ID3D12Device> device;
  CHECK(make_device(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  ComPtr<IDXGIFactory4> factory;
  ComPtr<IDXGIAdapter3> adapter;
  CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
  CHECK(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter)));

  const D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  ComPtr<ID3D12CommandQueue> queue;
  CHECK(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)));

  ComPtr<ID3D12CommandAllocator> empty_alloc;
  ComPtr<ID3D12GraphicsCommandList> empty_list;
  CHECK(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&empty_alloc)));
  CHECK(device->CreateCommandList(0, queue_desc.Type, empty_alloc.Get(), nullptr, IID_PPV_ARGS(&empty_list)));
  CHECK(empty_list->Close());

  auto usage = [&]() -> INT64 {
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(execute(device.Get(), queue.Get(), empty_list.Get())) ||
        FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
      return -1;
    return INT64(info.CurrentUsage);
  };

  D3D12_ROOT_PARAMETER parameters[2]{};
  parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[0].Constants = {0, 0, 1};
  parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  auto rs = root_signature(device.Get(), {2, parameters});
  if (!expect(rs != nullptr, "the root signature is refused"))
    return verdict();
  D3D12_COMPUTE_PIPELINE_STATE_DESC compute_desc{rs.Get(), bytecode(cs)};
  ComPtr<ID3D12PipelineState> compute;
  CHECK(device->CreateComputePipelineState(&compute_desc, IID_PPV_ARGS(&compute)));

  struct Dispatch {
    UINT n;
    D3D12_DISPATCH_ARGUMENTS dispatch;
  };
  D3D12_INDIRECT_ARGUMENT_DESC args[2]{};
  args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
  args[0].Constant = {0, 0, 1};
  args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
  const D3D12_COMMAND_SIGNATURE_DESC sig_desc{sizeof(Dispatch), 2, args};
  ComPtr<ID3D12CommandSignature> sig;
  CHECK(device->CreateCommandSignature(&sig_desc, rs.Get(), IID_PPV_ARGS(&sig)));

  constexpr UINT kMaxCommands = 8192;
  constexpr UINT kAllocators = 16;
  constexpr UINT kVerify = 4;

  auto dispatches = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sizeof(Dispatch) * kMaxCommands,
                           D3D12_RESOURCE_STATE_GENERIC_READ);
  auto counts = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, 16, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto words = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, kVerify * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto zeros = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, kVerify * 4, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto readback = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, kVerify * 4, D3D12_RESOURCE_STATE_COPY_DEST);
  if (!expect(dispatches && counts && words && zeros && readback, "the buffers are refused"))
    return verdict();

  Dispatch *mapped_dispatches = nullptr;
  CHECK(dispatches->Map(0, nullptr, reinterpret_cast<void **>(&mapped_dispatches)));
  for (UINT i = 0; i < kMaxCommands; i++)
    mapped_dispatches[i] = {i % kVerify, {1, 1, 1}};
  dispatches->Unmap(0, nullptr);

  UINT *mapped_counts = nullptr;
  CHECK(counts->Map(0, nullptr, reinterpret_cast<void **>(&mapped_counts)));
  mapped_counts[0] = 1;
  mapped_counts[1] = kVerify;
  counts->Unmap(0, nullptr);

  UINT *mapped_zeros = nullptr;
  CHECK(zeros->Map(0, nullptr, reinterpret_cast<void **>(&mapped_zeros)));
  for (UINT i = 0; i < kVerify; i++)
    mapped_zeros[i] = 0;
  zeros->Unmap(0, nullptr);

  auto verify_indirect = [&](const char *label) {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    CHECK(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&alloc)));
    CHECK(device->CreateCommandList(0, queue_desc.Type, alloc.Get(), compute.Get(), IID_PPV_ARGS(&list)));
    transition(list.Get(), words.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyBufferRegion(words.Get(), 0, zeros.Get(), 0, kVerify * 4);
    transition(list.Get(), words.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->SetComputeRootSignature(rs.Get());
    list->SetComputeRootUnorderedAccessView(1, words->GetGPUVirtualAddress());
    list->ExecuteIndirect(sig.Get(), kVerify, dispatches.Get(), 0, counts.Get(), sizeof(UINT));
    transition(list.Get(), words.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(readback.Get(), 0, words.Get(), 0, kVerify * 4);
    transition(list.Get(), words.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    expect(SUCCEEDED(submit(device.Get(), queue.Get(), list.Get())), label);
    UINT *out = nullptr;
    CHECK(readback->Map(0, nullptr, reinterpret_cast<void **>(&out)));
    UINT wrong = 0;
    for (UINT i = 0; i < kVerify; i++)
      wrong += out[i] != i + 1;
    readback->Unmap(0, nullptr);
    expect(wrong == 0, "%s: %u of %u words wrong", label, wrong, kVerify);
    return 0;
  };

  step("warmup");
  verify_indirect("warmup");
  const INT64 base = usage();
  expect(base >= 0, "baseline usage query failed");

  step("burst");
  {
    std::vector<ComPtr<ID3D12CommandAllocator>> allocators(kAllocators);
    std::vector<ComPtr<ID3D12GraphicsCommandList>> lists(kAllocators);
    for (UINT i = 0; i < kAllocators; i++) {
      CHECK(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocators[i])));
      CHECK(device->CreateCommandList(0, queue_desc.Type, allocators[i].Get(), compute.Get(), IID_PPV_ARGS(&lists[i])));
      lists[i]->SetComputeRootSignature(rs.Get());
      lists[i]->SetComputeRootUnorderedAccessView(1, words->GetGPUVirtualAddress());
      lists[i]->ExecuteIndirect(sig.Get(), kMaxCommands, dispatches.Get(), 0, counts.Get(), 0);
      CHECK(submit(device.Get(), queue.Get(), lists[i].Get()));
    }
  }
  // all burst allocators are released, so their ICBs now sit in the device's pool
  const INT64 peak = usage();
  const INT64 burst = peak - base;
  printf("usage MB: base %.1f peak %.1f burst %.1f\n", base / 1048576.0, peak / 1048576.0, burst / 1048576.0);
  expect(burst >= (16ll << 20), "burst took only %.1f MB; expected >= 16 MB of pooled ICBs", burst / 1048576.0);

  step("immediate reuse");
  verify_indirect("immediate reuse");

  // a game that goes on with one list a frame needs one pooled buffer, not the whole burst
  step("surplus under steady use");
  const ULONGLONG until = GetTickCount64() + 3000;
  while (GetTickCount64() < until) {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    CHECK(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&alloc)));
    CHECK(device->CreateCommandList(0, queue_desc.Type, alloc.Get(), compute.Get(), IID_PPV_ARGS(&list)));
    list->SetComputeRootSignature(rs.Get());
    list->SetComputeRootUnorderedAccessView(1, words->GetGPUVirtualAddress());
    list->ExecuteIndirect(sig.Get(), kMaxCommands, dispatches.Get(), 0, counts.Get(), 0);
    CHECK(submit(device.Get(), queue.Get(), list.Get()));
    Sleep(16);
  }
  const INT64 busy = usage() - base;
  printf("under steady use MB: kept %.1f of %.1f\n", busy / 1048576.0, burst / 1048576.0);
  expect(busy <= burst / 4, "steady use of one list still keeps %.1f MB of %.1f MB", busy / 1048576.0,
         burst / 1048576.0);

  step("idle drain");
  Sleep(2500);
  const INT64 after = usage();
  const INT64 kept = after - base;
  printf("after 2.5s idle MB: total %.1f kept %.1f of %.1f\n", after / 1048576.0, kept / 1048576.0, burst / 1048576.0);
  expect(kept <= burst / 4, "still keeping %.1f MB of %.1f MB after 2.5s idle", kept / 1048576.0, burst / 1048576.0);

  step("post-drain reuse");
  verify_indirect("post-drain reuse");

  return verdict();
}
