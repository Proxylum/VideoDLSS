# ---- HLSL -> embedded bytecode headers (DXC, SM 6.0 so WARP can run the tests) ----
find_package(directx-dxc CONFIG QUIET)
if(NOT DIRECTX_DXC_TOOL)
  find_program(DIRECTX_DXC_TOOL dxc.exe HINTS "$ENV{WindowsSdkVerBinPath}x64" "$ENV{WindowsSdkBinPath}$ENV{WindowsSDKVersion}x64")
endif()
if(NOT DIRECTX_DXC_TOOL)
  message(FATAL_ERROR "dxc.exe not found: install the vcpkg port directx-dxc or a Windows SDK with DXC")
endif()
message(STATUS "DXC: ${DIRECTX_DXC_TOOL}")
set(DLSSVID_SHADER_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen)
set(DLSSVID_SHADER_HEADERS "")
# the tests compile a frozen copy of the NR resolve with the same function and compare its bytecode with the product's (PR-8)
set(DLSSVID_CORE_SHADER_GEN_DIR ${DLSSVID_SHADER_GEN_DIR} CACHE INTERNAL "generated shader headers of dlssvid_core")
set(DLSSVID_DXC_TOOL ${DIRECTX_DXC_TOOL} CACHE INTERNAL "dxc.exe found by core")
# shared shader fragments (NR: NrEdited.hlsli): every rule depends on them, an edit rebuilds the bytecode (test build.shader_include_deps;
# GLOB_RECURSE - the NR shaders lie two levels down)
file(GLOB_RECURSE DLSSVID_SHADER_INCLUDES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.hlsli)
function(dlssvid_compile_shader hlsl entry profile var out_name)
  set(out ${DLSSVID_SHADER_GEN_DIR}/viewport/shaders/${out_name})
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${DLSSVID_SHADER_GEN_DIR}/viewport/shaders
    COMMAND ${DIRECTX_DXC_TOOL} -nologo -T ${profile} -E ${entry} -O3 -Qstrip_debug -Qstrip_reflect -Fh ${out} -Vn ${var} ${hlsl}
    DEPENDS ${hlsl} ${DLSSVID_SHADER_INCLUDES}
    COMMENT "DXC ${profile} ${hlsl}:${entry}"
    VERBATIM)
  set(DLSSVID_SHADER_HEADERS ${DLSSVID_SHADER_HEADERS} ${out} PARENT_SCOPE)
endfunction()
dlssvid_compile_shader(${CMAKE_CURRENT_SOURCE_DIR}/viewport/shaders/Composite.hlsl VSMain vs_6_0 g_CompositeVS Composite_vs.h)
dlssvid_compile_shader(${CMAKE_CURRENT_SOURCE_DIR}/viewport/shaders/Composite.hlsl PSMain ps_6_0 g_CompositePS Composite_ps.h)
dlssvid_compile_shader(${CMAKE_CURRENT_SOURCE_DIR}/viewport/shaders/Arrows.hlsl VSMain vs_6_0 g_ArrowsVS Arrows_vs.h)
dlssvid_compile_shader(${CMAKE_CURRENT_SOURCE_DIR}/viewport/shaders/Arrows.hlsl PSMain ps_6_0 g_ArrowsPS Arrows_ps.h)
# Same, with an output sub-folder and extra DXC arguments (defines, include paths).
function(dlssvid_compile_shader_ex hlsl entry profile var subdir out_name)
  set(out ${DLSSVID_SHADER_GEN_DIR}/${subdir}/${out_name})
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${DLSSVID_SHADER_GEN_DIR}/${subdir}
    COMMAND ${DIRECTX_DXC_TOOL} -nologo -T ${profile} -E ${entry} -O3 -Qstrip_debug -Qstrip_reflect -Fh ${out} -Vn ${var} ${ARGN} ${hlsl}
    DEPENDS ${hlsl} ${CMAKE_SOURCE_DIR}/third_party/nis/NIS_Scaler.h ${DLSSVID_SHADER_INCLUDES}
    COMMENT "DXC ${profile} ${hlsl}:${entry} ${ARGN}"
    VERBATIM)
  set(DLSSVID_SHADER_HEADERS ${DLSSVID_SHADER_HEADERS} ${out} PARENT_SCOPE)
endfunction()
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/upscale/shaders/Resample.hlsl CSMain cs_6_0 g_ResampleCS stages/upscale/shaders Resample_cs.h)
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/upscale/shaders/Nis.hlsl main cs_6_0 g_NisScaleCS stages/upscale/shaders Nis_scale_cs.h
  -D NIS_SCALER=1 -I ${CMAKE_SOURCE_DIR}/third_party/nis)
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/upscale/shaders/Nis.hlsl main cs_6_0 g_NisSharpenCS stages/upscale/shaders Nis_sharpen_cs.h
  -D NIS_SCALER=0 -I ${CMAKE_SOURCE_DIR}/third_party/nis)
# stage 6: tonemap, the stub model and the NR resolve
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/tonemap/shaders/Tonemap.hlsl CSMain cs_6_0 g_TonemapCS stages/tonemap/shaders Tonemap_cs.h)
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/nr/shaders/StubNr.hlsl CSMain cs_6_0 g_StubNrCS stages/nr/shaders StubNr_cs.h)
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/nr/shaders/NrCompose.hlsl CSMain cs_6_0 g_NrComposeCS stages/nr/shaders NrCompose_cs.h)
# PR-8: the variant with the control mask and the low band of its G / B split (the default variant above stays the resolve of PR-7)
set(NR_MASK -D NR_CONTROL_MASK=1)
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/nr/shaders/NrCompose.hlsl CSMain cs_6_0 g_NrComposeMaskCS stages/nr/shaders NrComposeMask_cs.h ${NR_MASK})
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/nr/shaders/NrCompose.hlsl CSEditBox cs_6_0 g_NrEditBoxCS stages/nr/shaders NrEditBox_cs.h ${NR_MASK})
dlssvid_compile_shader_ex(${CMAKE_CURRENT_SOURCE_DIR}/stages/nr/shaders/NrCompose.hlsl CSEditGauss cs_6_0 g_NrEditGaussCS stages/nr/shaders NrEditGauss_cs.h ${NR_MASK})

add_library(dlssvid_core STATIC
  util/Log.h util/Log.cpp
  util/Error.h util/Error.cpp
  util/Half.h
  util/Sha256.h util/Sha256.cpp
  util/Paths.h util/Paths.cpp
  util/Subprocess.h util/Subprocess.cpp
  pipeline/Frame.h pipeline/Frame.cpp
  pipeline/IStage.h
  pipeline/Pipeline.h pipeline/Pipeline.cpp
  pipeline/ProcessRunner.h pipeline/ProcessRunner.cpp
  pipeline/ResultColour.h pipeline/ResultColour.cpp
  pipeline/ControlMask.h pipeline/ControlMask.cpp
  pipeline/NrPreview.h pipeline/NrPreview.cpp
  pipeline/FgProcess.h pipeline/FgProcess.cpp
  pipeline/PassFingerprint.h pipeline/PassFingerprint.cpp
  pipeline/PassVersions.h pipeline/PassVersions.cpp
  pipeline/PassDebris.h pipeline/PassDebris.cpp
  pipeline/Estimates.h pipeline/Estimates.cpp
  pipeline/SettingsNote.h pipeline/SettingsNote.cpp
  pipeline/ScenesPlan.h pipeline/ScenesPlan.cpp
  stages/scenes/ScenesStage.h stages/scenes/ScenesStage.cpp
  stages/ParamSchema.h stages/ParamSchema.cpp
  stages/StagePreset.h stages/StagePreset.cpp
  stages/StageColour.h
  stages/PresetLibrary.h stages/PresetLibrary.cpp
  gpu/D3D12Device.h gpu/D3D12Device.cpp
  gpu/GpuFrameCache.h gpu/GpuFrameCache.cpp
  io/VideoDecoder.h io/VideoDecoder.cpp
  io/SourceColor.h io/SourceColor.cpp
  io/NvdecSupport.h io/NvdecSupport.cpp io/NvdecFormat.h
  io/VideoEncoder.h io/VideoEncoder.cpp
  io/EncodeDefaults.h io/EncodeDefaults.cpp
  io/OutputFormat.h io/OutputFormat.cpp
  io/ResultFile.h io/ResultFile.cpp
  stages/passthrough/PassthroughStage.h stages/passthrough/PassthroughStage.cpp
  passes/PassImage.h passes/PassImage.cpp
  passes/Manifest.h passes/Manifest.cpp
  passes/PassFile.h passes/PassFile.cpp
  passes/PassSequence.h passes/PassSequence.cpp
  passes/formats/ExrIO.h passes/formats/ExrIO.cpp
  passes/formats/PngIO.h passes/formats/PngIO.cpp
  passes/formats/TiffIO.h passes/formats/TiffIO.cpp
  passes/formats/NpzIO.h passes/formats/NpzIO.cpp
  passes/formats/RawIO.h passes/formats/RawIO.cpp
  passes/formats/ImageProbe.h passes/formats/ImageProbe.cpp
  convert/DepthConvert.h convert/DepthConvert.cpp
  convert/MvConvert.h convert/MvConvert.cpp
  convert/ColorConvert.h convert/ColorConvert.cpp convert/Bands.h
  convert/ColorPlan.h convert/ColorPlan.cpp
  convert/HdrTransfer.h convert/HdrTransfer.cpp
  convert/HdrGamut.h convert/HdrGamut.cpp
  convert/HdrRow.h convert/HdrRowAvx2.cpp
  convert/YuvConvert.h convert/YuvConvert.cpp
  convert/Warp.h convert/Warp.cpp
  convert/SceneCut.h convert/SceneCut.cpp
  passes/ScenesPass.h passes/ScenesPass.cpp
  passes/ControlMaskPass.h
  gpu/GpuFrame.h
  stages/flow/IFlowEstimator.h
  stages/flow/StubFlowEstimator.h stages/flow/StubFlowEstimator.cpp
  stages/flow/FlowStage.h stages/flow/FlowStage.cpp
  viewport/ViewportState.h viewport/ViewportState.cpp
  viewport/ViewportRenderer.h viewport/ViewportRenderer.cpp
  viewport/FrameStore.h viewport/FrameStore.cpp
  viewport/ViewportProxy.h viewport/ViewportProxy.cpp
  viewport/Project.h viewport/Project.cpp
  viewport/PipelinePreset.h viewport/PipelinePreset.cpp
  gpu/ComputeKernel.h gpu/ComputeKernel.cpp
  passes/ImageMetrics.h passes/ImageMetrics.cpp
  stages/upscale/IUpscaler.h stages/upscale/IUpscaler.cpp
  stages/upscale/Jitter.h
  stages/upscale/BicubicUpscaler.h stages/upscale/BicubicUpscaler.cpp
  stages/upscale/NisUpscaler.h stages/upscale/NisUpscaler.cpp
  stages/upscale/DlssUpscaler.h stages/upscale/DlssUpscaler.cpp
  stages/upscale/Tiling.h stages/upscale/Tiling.cpp
  stages/upscale/WorkerUpscaler.h stages/upscale/WorkerUpscaler.cpp
  stages/upscale/UpscaleStage.h stages/upscale/UpscaleStage.cpp
  gpu/Ngx.h gpu/Ngx.cpp
  stages/tonemap/Tonemapper.h stages/tonemap/Tonemapper.cpp
  stages/nr/INrBackend.h stages/nr/INrBackend.cpp
  stages/nr/NgxNrBackend.h stages/nr/NgxNrBackend.cpp
  stages/nr/StubNrBackend.h stages/nr/StubNrBackend.cpp
  stages/nr/NrCompose.h stages/nr/NrCompose.cpp
  stages/nr/NrLowpass.h stages/nr/NrLowpass.cpp
  stages/nr/NrStage.h stages/nr/NrStage.cpp
  stages/nr/NrPatch.h stages/nr/NrPatch.cpp
  stages/fg/IFrameGenerator.h stages/fg/IFrameGenerator.cpp
  stages/fg/BlendFrameGenerator.h stages/fg/BlendFrameGenerator.cpp
  stages/fg/DlssgFrameGenerator.h stages/fg/DlssgFrameGenerator.cpp
  stages/fg/RifeFrameGenerator.h stages/fg/RifeFrameGenerator.cpp
  stages/fg/FgStage.h stages/fg/FgStage.cpp
  ${DLSSVID_SHADER_HEADERS}
  ml/ModelRegistry.h ml/ModelRegistry.cpp
  stages/depth/IDepthEstimator.h
  stages/depth/DepthPreprocess.h stages/depth/DepthPreprocess.cpp
  stages/depth/DepthModels.h stages/depth/DepthModels.cpp
  stages/depth/DepthPostProcess.h stages/depth/DepthPostProcess.cpp
  stages/depth/StubDepthEstimator.h stages/depth/StubDepthEstimator.cpp
  stages/depth/WorkerDepthEstimator.h stages/depth/WorkerDepthEstimator.cpp
  stages/depth/DepthStage.h stages/depth/DepthStage.cpp
)

if(DLSSVID_WITH_CUDA)
  target_sources(dlssvid_core PRIVATE gpu/CudaInterop.h gpu/CudaInterop.cpp
    stages/flow/OfaFlowEstimator.h stages/flow/OfaFlowEstimator.cpp)
  target_link_libraries(dlssvid_core PUBLIC CUDA::cudart CUDA::cuda_driver)
  target_include_directories(dlssvid_core PUBLIC ${NV_OPTICAL_FLOW_SDK_INCLUDE_DIR})
endif()

if(DLSSVID_WITH_TENSORRT)
  target_sources(dlssvid_core PRIVATE
    ml/TrtLoader.h ml/TrtLoader.cpp
    ml/TrtEngine.h ml/TrtEngine.cpp
    stages/depth/TrtDepthEstimator.h stages/depth/TrtDepthEstimator.cpp
    stages/flow/TrtFlowEstimator.h stages/flow/TrtFlowEstimator.cpp
    stages/upscale/TrtUpscaler.h stages/upscale/TrtUpscaler.cpp)
  target_include_directories(dlssvid_core PUBLIC ${TENSORRT_INCLUDE_DIR})
endif()

target_include_directories(dlssvid_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${DLSSVID_SHADER_GEN_DIR})
# TASK-0080: the AVX2 row of the HDR -> SDR transfer; called only when the CPU runs AVX2 (hdrrow::HasAvx2), the rest of core stays SSE2
set_source_files_properties(convert/HdrRowAvx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
target_link_libraries(dlssvid_core
  PUBLIC
    dlssvid_settings
    spdlog::spdlog
    nlohmann_json::nlohmann_json
    Microsoft::DirectX-Headers
    Microsoft::DirectX-Guids
    ffmpeg::ffmpeg
    OpenEXR::OpenEXR
    PNG::PNG
    TIFF::TIFF
    ZLIB::ZLIB
    d3d12 dxgi dxguid bcrypt winhttp
)

# ---- stage 6: the caller module the Neural Rendering snippet accepts (nvngx.dll_dlssvid.dll, docs/architecture.md) ----
add_library(dlssvid_nr_forwarder SHARED stages/nr/forwarder/Forwarder.cpp)
set_target_properties(dlssvid_nr_forwarder PROPERTIES OUTPUT_NAME "nvngx.dll_dlssvid" PREFIX "" SUFFIX ".dll")
target_compile_definitions(dlssvid_nr_forwarder PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
add_dependencies(dlssvid_core dlssvid_nr_forwarder)

# ---- stage 5: NVIDIA Image Scaling (vendored, MIT) and the DLSS SDK (NGX) ----
target_include_directories(dlssvid_core PUBLIC ${CMAKE_SOURCE_DIR}/third_party/nis)
if(DLSSVID_WITH_DLSS)
  target_include_directories(dlssvid_core PUBLIC ${DLSS_SDK_ROOT}/include)
  target_link_libraries(dlssvid_core PUBLIC ${DLSSVID_NGX_LIB})
endif()
