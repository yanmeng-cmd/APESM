/*
|   Design    |   DSP   |  DSP power(mw)  |  delay(ns) | 
|-------------|---------|-----------------|------------|
| dsp_comb_8  |     1   |       839       |    9.578   |
| dsp_comb_16 |     1   |       961       |    10.181  |

*/


`timescale 1ns / 1ps
// (* use_dsp = "yes" *)
// module dsp_comb(
//     input  wire [7:0]  A,
//     input  wire [7:0]  B,
//     output wire [15:0] P
// );
//     assign P = A * B;
// endmodule


(* use_dsp = "yes" *)
module dsp_comb(
    input  wire [15:0]  A,
    input  wire [15:0]  B,
    output wire [31:0]  P
);
    assign P = A * B;
endmodule
