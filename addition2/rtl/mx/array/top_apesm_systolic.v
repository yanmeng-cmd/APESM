// Self-contained INT8 systolic grid; arithmetic PE source: eval/rtl/apesm_mac_pe.v.
// Two-cycle operand forwarding, 24-bit accumulator, K=32 stream controlled externally.
module top_apesm_systolic #(parameter N=8, parameter USE_HP=1, parameter ARITH_STAGES=2)(
 input i_clk,input rst_n,input [8*N-1:0] west,north,
 input [N-1:0] west_valid,north_valid,
 output [24*N*N-1:0] accumulators,output result_valid);
 wire [8*N*N-1:0] right,bottom;
 wire [N*N-1:0] vr,vb;
 genvar i,j;
 generate for(i=0;i<N;i=i+1)begin:row
 for(j=0;j<N;j=j+1)begin:col
 wire [7:0] l,t;wire vl,vt;
 if(j==0)begin assign l=west[8*i+:8];assign vl=west_valid[i];end
 else begin assign l=right[8*(i*N+j-1)+:8];assign vl=vr[i*N+j-1];end
 if(i==0)begin assign t=north[8*j+:8];assign vt=north_valid[j];end
 else begin assign t=bottom[8*((i-1)*N+j)+:8];assign vt=vb[(i-1)*N+j];end
 apesm_mac_pe #(.USE_HP(USE_HP),.ACC_WIDTH(24),.ARITH_STAGES(ARITH_STAGES)) pe(
 .i_clk(i_clk),.rst_n(rst_n),.i_data_left(l),.i_data_top(t),.i_valid_left(vl),.i_valid_top(vt),
 .o_data_right(right[8*(i*N+j)+:8]),.o_data_bottom(bottom[8*(i*N+j)+:8]),
 .o_valid_right(vr[i*N+j]),.o_valid_bottom(vb[i*N+j]),.o_acc(accumulators[24*(i*N+j)+:24]));
 end end endgenerate
 assign result_valid=vr[N*N-1]&vb[N*N-1];
endmodule
module apesm_array_hp(input i_clk,input rst_n,input [63:0] west,north,
 input [7:0] west_valid,north_valid,output [1535:0] accumulators,output result_valid);
 top_apesm_systolic #(.N(8),.USE_HP(1)) grid(.i_clk(i_clk),.rst_n(rst_n),.west(west),.north(north),.west_valid(west_valid),.north_valid(north_valid),.accumulators(accumulators),.result_valid(result_valid));
endmodule
module apesm_array_lp(input i_clk,input rst_n,input [63:0] west,north,
 input [7:0] west_valid,north_valid,output [1535:0] accumulators,output result_valid);
 top_apesm_systolic #(.N(8),.USE_HP(0)) grid(.i_clk(i_clk),.rst_n(rst_n),.west(west),.north(north),.west_valid(west_valid),.north_valid(north_valid),.accumulators(accumulators),.result_valid(result_valid));
endmodule
