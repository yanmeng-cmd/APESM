module dut_comb(input wire [15:0] a,b, output wire [31:0] p);
wire [15:0] ai=a,bi=b; wire [31:0] po; assign p=po;
Approxi_Multi #(.approximate_bit(18)) core (.a(ai),.b(bi),.product(po));
endmodule
