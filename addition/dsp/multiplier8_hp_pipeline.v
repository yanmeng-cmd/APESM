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

//// Top-level 8x8 HP approximate multiplier.
//module top_multiplier8_hp (
//    input  wire [7:0] A_multiplicand,
//    input  wire [7:0] B_multiplier,
//    output wire [15:0] final_product
//);

//    wire [15:0] row0;
//    wire [15:0] row1;

//    wire carry_low_to_center;
//    wire carry_center_to_high;

//    pp_low_hp u_pp_low (
//        .A_multiplicand_low(A_multiplicand[3:0]),
//        .B_multiplier_low  (B_multiplier[3:0]),
//        .final_first_stage1(row0[3:0]),
//        .weight3_carry     (carry_low_to_center)
//    );

//    pp_center_hp u_pp_center (
//        .A_multiplicand_center(A_multiplicand),
//        .B_multiplier_center  (B_multiplier),
//        .weight3_carry        (carry_low_to_center),
//        .final_first_stage2   (row0[7:4]),
//        .final_second_stage2  (row1[7:4]),
//        .carry_center_to_high (carry_center_to_high)
//    );

//    pp_high_hp u_pp_high (
//        .A_multiplicand_high(A_multiplicand[7:1]),
//        .B_multiplier_high  (B_multiplier[7:1]),
//        .carry_center_to_high(carry_center_to_high),
//        .final_first_stage3   (row0[15:8]),
//        .final_second_stage3  (row1[14:8])
//    );

//    assign final_product = {
//        row0[15:4] + {1'b0, row1[14:4]},
//        row0[3:0]
//    };

//endmodule





// Top-level 8x8 HP approximate multiplier (pipelined version).
module top_multiplier8_hp (
    input  wire        clk,              
    input  wire [7:0]  A_multiplicand,
    input  wire [7:0]  B_multiplier,
    output reg  [15:0] final_product     
);


    reg [7:0] reg_A;
    reg [7:0] reg_B;

    always @(posedge clk) begin
        reg_A <= A_multiplicand;
        reg_B <= B_multiplier;
    end


    wire [15:0] row0;
    wire [15:0] row1;

    wire carry_low_to_center;
    wire carry_center_to_high;

    pp_low_hp u_pp_low (
        .A_multiplicand_low(reg_A[3:0]),
        .B_multiplier_low  (reg_B[3:0]),
        .final_first_stage1(row0[3:0]),
        .weight3_carry     (carry_low_to_center)
    );

    pp_center_hp u_pp_center (
        .A_multiplicand_center(reg_A),
        .B_multiplier_center  (reg_B),
        .weight3_carry        (carry_low_to_center),
        .final_first_stage2   (row0[7:4]),
        .final_second_stage2  (row1[7:4]),
        .carry_center_to_high (carry_center_to_high)
    );

    pp_high_hp u_pp_high (
        .A_multiplicand_high(reg_A[7:1]),
        .B_multiplier_high  (reg_B[7:1]),
        .carry_center_to_high(carry_center_to_high),
        .final_first_stage3   (row0[15:8]),
        .final_second_stage3  (row1[14:8])
    );

    wire [15:0] comb_product;
    assign comb_product = {
        row0[15:4] + {1'b0, row1[14:4]},
        row0[3:0]
    };

    always @(posedge clk) begin
        final_product <= comb_product;
    end

endmodule


