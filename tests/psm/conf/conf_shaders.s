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
