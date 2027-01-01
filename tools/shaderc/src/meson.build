# pdirect-cc: SPIR-V to .agcsh. Links only the compiler half of RADV; the linker drops the functions that need a device.
pdirect_radv = []
foreach f : ['radv_shader.c', 'radv_shader_args.c', 'radv_shader_info.c', 'radv_pipeline.c', 'radv_pipeline_graphics.c',
             'radv_pipeline_compute.c', 'radv_aco_shader_info.h',
             'nir/radv_nir_export_multiview.c', 'nir/radv_nir_lower_abi.c', 'nir/radv_nir_lower_call_abi.c',
             'nir/radv_nir_lower_cooperative_matrix.c', 'nir/radv_nir_lower_descriptors.c',
             'nir/radv_nir_lower_fs_barycentric.c', 'nir/radv_nir_lower_fs_intrinsics.c',
             'nir/radv_nir_lower_hit_attrib_derefs.c', 'nir/radv_nir_lower_immediate_samplers.c',
             'nir/radv_nir_lower_intrinsics_early.c', 'nir/radv_nir_lower_io.c', 'nir/radv_nir_lower_opt_fs_frag_pos.c',
             'nir/radv_nir_lower_primitive_shading_rate.c', 'nir/radv_nir_lower_printf.c',
             'nir/radv_nir_lower_ray_queries.c', 'nir/radv_nir_lower_vs_inputs.c', 'nir/radv_nir_opt_fs_builtins.c',
             'nir/radv_nir_opt_tid_function.c', 'nir/radv_nir_remap_color_attachment.c', 'nir/radv_nir_rt_common.c',
             'nir/radv_nir_trim_fs_exports.c']
  pdirect_radv += files('../vulkan' / f)
endforeach

executable(
  'pdirect-cc',
  ['pdirect_cc.c', 'pdirect_bind.c', 'pdirect_write.c', 'agcsh.c', 'pdirect_stubs.c', pdirect_radv, radv_entrypoints[0], radv_drirc[1], sha1_h],
  include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_amd_common_llvm, inc_util, inc_virtio_gpu,
                         include_directories('../vulkan'), include_directories('../vulkan/nir')],
  link_with : [libamd_common, libamd_common_llvm, libamdgpu_addrlib],
  dependencies : [dep_libdrm_amdgpu, dep_thread, dep_dl, dep_m, idep_aco, idep_mesautil, idep_nir, idep_vulkan_util,
                  idep_vulkan_runtime, idep_vulkan_wsi, idep_amd_generated_headers, idep_xmlconfig, idep_vtn,
                  declare_dependency(sources : [radv_tracepoints[2], radv_tracepoints[3]])],
  c_args : [no_override_init_args, '-ffunction-sections', '-fdata-sections'],
  link_args : ['-Wl,--gc-sections'],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)
