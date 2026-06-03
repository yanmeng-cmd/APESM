/*
|      Design      |   LUT/FF   | total power(w)  | logic power(mw) |  delay(ns) | 
|------------------|------------|-----------------|-----------------|------------|
|   8bit-hp-pipe   |   44/32    |       0.192     |   < 0.001       |    3.738   |
|   8bit-lp-pipe   |   42/32    |       0.192     |   < 0.001       |    3.562   |
| 16bit-hhhh-pipe  |  227/216   |       0.213     |     0.002       |    4.156   |
| 16bit-llll-pipe  |  219/216   |       0.212     |     0.002       |    4.212   |  
----------------------------------------------------------------------------------
|   8bit-hp-comb   |     46/0   |    12.512(w)    |    332          |    8.708   |
|   8bit-lp-comb   |     42/0   |    11.948(w)    |    301          |    8.657   |
| 16bit-hhhh-comb  |    203/0   |    31.142(w)    |    1760         |    12.302  |
| 16bit-llll-comb  |    187/0   |    30.298(w)    |    1621         |    12.101  |
----------------------------------------------------------------------------------


|   Design    |   DSP   | total power(w)  | DSP power(mw) |  delay(ns) | 
|-------------|---------|-----------------|---------------|------------|
| dsp_pipe_8  |     1   |       0.209     |     0.001     |    2.602   |
| dsp_pipe_16 |     1   |       0.193     |     0.001     |    2.114   |


|   Design    |   DSP   |  DSP power(w)   |  delay(ns) | 
|-------------|---------|-----------------|------------|
| dsp_comb_8  |     1   |       0.839     |    9.578   |
| dsp_comb_16 |     1   |       0.961     |    10.181  |

*/



`timescale 1ns / 1ps

// 16x16 tiled multiplier using four HP 8x8 blocks.
// module multiplier16_hhhh (
//     input  wire [15:0] A_multiplicand,
//     input  wire [15:0] B_multiplier,
    
//     output wire [31:0] final_product
// );

//     wire [7:0] Ah = A_multiplicand[15:8];
//     wire [7:0] Al = A_multiplicand[7:0];
//     wire [7:0] Bh = B_multiplier[15:8];
//     wire [7:0] Bl = B_multiplier[7:0];

//     wire [15:0] P_low;
//     wire [15:0] P_mid1;
//     wire [15:0] P_mid2;
//     wire [15:0] P_high;

//     top_multiplier8_hp u_mul_low_low (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bl),
//         .final_product (P_low)
//     );

//     top_multiplier8_hp u_mul_low_high (
//         .A_multiplicand(Al),
//         .B_multiplier  (Bh),
//         .final_product (P_mid1)
//     );

//     top_multiplier8_hp u_mul_high_low (
//         .A_multiplicand(Ah),
//         .B_multiplier  (Bl),
//         .final_product (P_mid2)
//     );

//     top_multiplier8_hp u_mul_high_high (
//         .A_multiplicand(Ah),
//         .B_multiplier  (Bh),
//         .final_product (P_high)
//     );

//     wire [31:0] P_high_shifted = {P_high, 16'b0};
//     wire [31:0] P_mid1_shifted = {8'b0, P_mid1, 8'b0};
//     wire [31:0] P_mid2_shifted = {8'b0, P_mid2, 8'b0};
//     wire [31:0] P_low_extended = {16'b0, P_low};
//     wire [31:0] mid_sum        = P_mid1_shifted + P_mid2_shifted;

//     assign final_product = P_high_shifted + mid_sum + P_low_extended;

// endmodule





// 16x16 tiled multiplier (pipelined version).
module multiplier16_hhhh (
   input  wire        clk,
   input  wire [15:0] A_multiplicand,
   input  wire [15:0] B_multiplier,
   output reg  [31:0] final_product
);

   reg [15:0] reg_A;
   reg [15:0] reg_B;
   always @(posedge clk) begin
       reg_A <= A_multiplicand;
       reg_B <= B_multiplier;
   end

   wire [7:0] Ah = reg_A[15:8];
   wire [7:0] Al = reg_A[7:0];
   wire [7:0] Bh = reg_B[15:8];
   wire [7:0] Bl = reg_B[7:0];

   wire [15:0] P_low, P_mid1, P_mid2, P_high;

   top_multiplier8_hp u_mul_low_low  (.clk(clk), .A_multiplicand(Al), .B_multiplier(Bl), .final_product(P_low));
   top_multiplier8_hp u_mul_low_high  (.clk(clk), .A_multiplicand(Al), .B_multiplier(Bh), .final_product(P_mid1));
   top_multiplier8_hp u_mul_high_low  (.clk(clk), .A_multiplicand(Ah), .B_multiplier(Bl), .final_product(P_mid2));
   top_multiplier8_hp u_mul_high_high (.clk(clk), .A_multiplicand(Ah), .B_multiplier(Bh), .final_product(P_high));

   reg [31:0] P_high_shifted, P_mid1_shifted, P_mid2_shifted, P_low_extended;
    
   always @(posedge clk) begin
       P_high_shifted <= {P_high, 16'b0};
       P_mid1_shifted <= {8'b0, P_mid1, 8'b0};
       P_mid2_shifted <= {8'b0, P_mid2, 8'b0};
       P_low_extended <= {16'b0, P_low};
   end

   always @(posedge clk) begin
       final_product <= P_high_shifted + P_mid1_shifted + P_mid2_shifted + P_low_extended;
   end

endmodule
