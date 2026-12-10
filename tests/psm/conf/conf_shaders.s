// Conformance test shaders (hand-written RDNA2, GFX10.1; gen_shaders.py assembles them into conf_shaders.h).
// Register conventions (Kyty's front end): CS user SGPRs s0.., then the group ids; thread ids v0..v2.
// VS user SGPRs s8.., vertex index v5, instance index v8. PS user SGPRs s0.., persp-centre I/J v0/v1.

//@ cs_fill   s[0:3] V# stride 4, s4 value, s5 group id (64 threads): dst[i] = value + i
	s_lshl_b32 s6, s5, 6
	v_add_nc_u32_e32 v1, s6, v0
	v_add_nc_u32_e32 v2, s4, v1
	buffer_store_dword v2, v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_copy   s[0:3] V# src, s[4:7] V# dst (stride 4), s8 xor value, s9 group id: dst[i] = src[i] ^ value
	s_lshl_b32 s10, s9, 6
	v_add_nc_u32_e32 v1, s10, v0
	buffer_load_dword v2, v1, s[0:3], 0 idxen
	v_xor_b32_e32 v2, s8, v2
	buffer_store_dword v2, v1, s[4:7], 0 idxen
	s_endpgm

//@ cs_image_to_buffer   s[0:7] T#, s[8:11] V# dst (stride 16), s12 width, s13/s14 group id (8x8): dst[y*w+x] = rgba32f
	s_lshl_b32 s13, s13, 3
	s_lshl_b32 s14, s14, 3
	v_add_nc_u32_e32 v0, s13, v0
	v_add_nc_u32_e32 v1, s14, v1
	image_load v[2:5], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_mul_lo_u32 v6, v1, s12
	v_add_nc_u32_e32 v6, v6, v0
	buffer_store_dwordx4 v[2:5], v6, s[8:11], 0 idxen
	s_endpgm

//@ cs_image_fill   s[0:7] T# (storage), s[8:11] colour, s12/s13 group id (8x8)
	s_lshl_b32 s12, s12, 3
	s_lshl_b32 s13, s13, 3
	v_add_nc_u32_e32 v0, s12, v0
	v_add_nc_u32_e32 v1, s13, v1
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, s9
	v_mov_b32_e32 v4, s10
	v_mov_b32_e32 v5, s11
	image_store v[2:5], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ vs_pull   s[8:11] V# stride 32 {pos xyzw, attr xyzw}, s12 x step per instance
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[12:15], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_u32_e32 v9, v8
	v_mul_f32_e32 v9, s12, v9
	v_add_f32_e32 v0, v0, v9
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_full   full-screen triangle from the vertex index, s8 = depth: attr = uv
	v_and_b32_e32 v0, 1, v5
	v_and_b32_e32 v1, 2, v5
	v_cvt_f32_u32_e32 v0, v0
	v_cvt_f32_u32_e32 v1, v1
	v_mul_f32_e32 v12, 2.0, v0
	v_mov_b32_e32 v13, v1
	v_mul_f32_e32 v0, 4.0, v0
	v_mul_f32_e32 v1, 2.0, v1
	v_subrev_f32_e32 v0, 1.0, v0
	v_subrev_f32_e32 v1, 1.0, v1
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, 1.0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 1.0
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ ps_color   s[0:3] colour
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ ps_mrt2   s[0:3] colour 0, s[4:7] colour 1
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	v_mov_b32_e32 v4, s4
	v_mov_b32_e32 v5, s5
	v_mov_b32_e32 v6, s6
	v_mov_b32_e32 v7, s7
	exp mrt0 v0, v1, v2, v3
	exp mrt1 v4, v5, v6, v7 done vm
	s_endpgm

//@ ps_attr   s0: unused (one user SGPR), m0 from s1: colour = attr0
	s_mov_b32 m0, s1
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p1_f32_e32 v4, v0, attr0.z
	v_interp_p1_f32_e32 v5, v0, attr0.w
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	v_interp_p2_f32_e32 v4, v1, attr0.z
	v_interp_p2_f32_e32 v5, v1, attr0.w
	exp mrt0 v2, v3, v4, v5 done vm
	s_endpgm

//@ ps_cbuf   s[0:3] V# constants: colour = constants[4..7]
	s_buffer_load_dwordx4 s[4:7], s[0:3], 0x10
	v_mov_b32_e32 v0, s4
	v_mov_b32_e32 v1, s5
	v_mov_b32_e32 v2, s6
	v_mov_b32_e32 v3, s7
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ ps_tex   s[0:7] T#, s[8:11] S#, m0 from s12: colour = texture(attr0.xy)
	s_mov_b32 m0, s12
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	image_sample v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	exp mrt0 v4, v5, v6, v7 done vm
	s_endpgm

//@ ps_kill   discards where the pixel's x is odd; s[0:3] colour (SPI_PS_INPUT POS_X -> v2)
	v_cvt_u32_f32_e32 v4, v2
	v_and_b32_e32 v4, 1, v4
	v_cmpx_eq_u32_e32 0, v4
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ vs_table   s[8:9] vertex buffer table, s[10:11] attribute table (the engine's embedded fetch): pos v0.., attr v12..
	s_load_dword s16, s[10:11], 0x0
	s_load_dword s17, s[10:11], 0x4
	s_mov_b64 vcc, -1
	v_cndmask_b32_e32 v9, v8, v5, vcc
	s_load_dwordx4 s[20:23], s[8:9], 0x0
	s_load_dwordx4 s[24:27], s[8:9], 0x10
	buffer_load_format_xyzw v[0:3], v9, s[20:23], 0 idxen
	buffer_load_format_xyzw v[12:15], v9, s[24:27], 0 idxen
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ cs_append   s[0:3] V# (stride 4): dst[0] += 1 for every thread (atomic)
	v_mov_b32_e32 v1, 1
	v_mov_b32_e32 v2, 0
	buffer_atomic_add v1, v2, s[0:3], 0 idxen
	s_endpgm

//@ cs_srt   s[0:1] pointer to a table {V# dst}, s2 value, s3 group id: dst[i] = value + i (descriptor read from memory)
	s_load_dwordx4 s[4:7], s[0:1], 0x10
	s_lshl_b32 s8, s3, 6
	v_add_nc_u32_e32 v1, s8, v0
	v_add_nc_u32_e32 v2, s2, v1
	buffer_store_dword v2, v1, s[4:7], 0 idxen
	s_endpgm

//@ cs_lds   s[0:3] V# dst, s4 group id (64 threads): through LDS: dst[g*64+i] = lds[63-i] = (63-i)*3
	s_mov_b32 m0, -1
	v_mul_u32_u24_e32 v1, 3, v0
	v_lshlrev_b32_e32 v2, 2, v0
	ds_write_b32 v2, v1
	s_barrier
	v_sub_nc_u32_e32 v3, 63, v0
	v_lshlrev_b32_e32 v3, 2, v3
	ds_read_b32 v4, v3
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v5, s5, v0
	buffer_store_dword v4, v5, s[0:3], 0 idxen
	s_endpgm

//@ ps_tex_lod   s[0:7] T#, s[8:11] S#, s12 lod, m0 from s13: colour = textureLod(attr0.xy, lod)
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v3, v0, attr0.x
	v_interp_p1_f32_e32 v4, v0, attr0.y
	v_interp_p2_f32_e32 v3, v1, attr0.x
	v_interp_p2_f32_e32 v4, v1, attr0.y
	v_mov_b32_e32 v5, s12
	image_sample_l v[6:9], v[3:5], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	exp mrt0 v6, v7, v8, v9 done vm
	s_endpgm

//@ ps_depth   s0 depth, s[4:7] colour: exports depth
	v_mov_b32_e32 v0, s4
	v_mov_b32_e32 v1, s5
	v_mov_b32_e32 v2, s6
	v_mov_b32_e32 v3, s7
	v_mov_b32_e32 v4, s0
	exp mrt0 v0, v1, v2, v3
	exp mrtz v4, off, off, off done vm
	s_endpgm

//@ cs_vec4   s[0:3] V# dst (stride 16), s4 group id (64 threads): dst[i] = (float i, 1, 2, 3)
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v0, s5, v0
	v_cvt_f32_u32_e32 v2, v0
	v_mov_b32_e32 v3, 1.0
	v_mov_b32_e32 v4, 2.0
	v_mov_b32_e32 v5, 0x40400000
	buffer_store_dwordx4 v[2:5], v0, s[0:3], 0 idxen
	s_endpgm

//@ cs_2d   s[0:3] V# dst (stride 4), s4 width, s5/s6 group id (8x8): dst[y*w+x] = x | y << 16
	s_lshl_b32 s5, s5, 3
	s_lshl_b32 s6, s6, 3
	v_add_nc_u32_e32 v0, s5, v0
	v_add_nc_u32_e32 v1, s6, v1
	v_mul_lo_u32 v2, v1, s4
	v_add_nc_u32_e32 v2, v2, v0
	v_lshlrev_b32_e32 v3, 16, v1
	v_or_b32_e32 v3, v3, v0
	buffer_store_dword v3, v2, s[0:3], 0 idxen
	s_endpgm

//@ cs_array_to_buffer   s[0:7] T# (2D array), s[8:11] V# dst (stride 16), s12 width, s13 slice, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_mip_to_buffer   s[0:7] T#, s[8:11] V# dst (stride 16), s12 width, s13 mip, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load_mip v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_volume_to_buffer   s[0:7] T# (3D), s[8:11] V# dst (stride 16), s12 width, s13 z, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_formatted   s[0:3] V# src (formatted), s[4:7] V# dst (stride 16), s8 group id (64 threads): dst[i] = src[i]
	s_lshl_b32 s9, s8, 6
	v_add_nc_u32_e32 v0, s9, v0
	buffer_load_format_xyzw v[2:5], v0, s[0:3], 0 idxen
	buffer_store_dwordx4 v[2:5], v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_gds   s0 group id (64 threads): every thread adds 1 to GDS dword 0
	s_mov_b32 m0, 0x10000
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v2, 1
	ds_add_u32 v1, v2 gds
	s_endpgm

//@ ps_cube   s[0:7] T# (cube), s[8:11] S#, s12 face, m0 from s13: colour = the face at attr0.xy
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	v_add_f32_e32 v2, 1.0, v2
	v_add_f32_e32 v3, 1.0, v3
	v_mov_b32_e32 v4, s12
	image_sample_lz v[5:8], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_CUBE
	exp mrt0 v5, v6, v7, v8 done vm
	s_endpgm

//@ ps_shadow   s[0:7] T# depth, s[8:11] S# (compare), s12 reference, m0 from s13: colour = compare(attr0.xy)
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v3, v0, attr0.x
	v_interp_p1_f32_e32 v4, v0, attr0.y
	v_interp_p2_f32_e32 v3, v1, attr0.x
	v_interp_p2_f32_e32 v4, v1, attr0.y
	v_mov_b32_e32 v2, s12
	image_sample_c_lz v5, v[2:4], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
	v_mov_b32_e32 v6, 1.0
	exp mrt0 v5, v5, v5, v6 done vm
	s_endpgm

//@ vs_rotate   s[8:11] V# stride 32, s12 cos, s13 sin: rotates the position around z, z += x * 0.1 (exact position across programs)
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	v_mul_f32_e32 v10, s12, v0
	v_mul_f32_e32 v11, s13, v0
	v_mul_f32_e32 v12, s13, v1
	v_mul_f32_e32 v13, s12, v1
	v_sub_f32_e32 v10, v10, v12
	v_add_f32_e32 v11, v11, v13
	v_mov_b32_e32 v14, 0x3dcccccd
	v_mac_f32_e32 v2, v14, v10
	exp pos0 v10, v11, v2, v3 done
	exp param0 v10, v11, v2, v3
	s_endpgm

//@ vs_rotate2   vs_rotate with one more exported parameter (another program, the same position)
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	v_mul_f32_e32 v10, s12, v0
	v_mul_f32_e32 v11, s13, v0
	v_mul_f32_e32 v12, s13, v1
	v_mul_f32_e32 v13, s12, v1
	v_sub_f32_e32 v10, v10, v12
	v_add_f32_e32 v11, v11, v13
	v_mov_b32_e32 v14, 0x3dcccccd
	v_mac_f32_e32 v2, v14, v10
	v_mul_f32_e32 v20, v10, v11
	v_add_f32_e32 v21, v20, v2
	exp pos0 v10, v11, v2, v3 done
	exp param0 v20, v21, v2, v3
	s_endpgm
