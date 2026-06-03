/*
|   Design    |   DSP   | total power(mw) | DSP power(mw) |  delay(ns) | 
|-------------|---------|-----------------|---------------|------------|
| dsp_pipe_8  |     1   |       209       |     0.001     |    2.602   |
| dsp_pipe_16 |     1   |       193       |     0.001     |    2.114   |
*/



`timescale 1ns / 1ps

//(* use_dsp = "yes" *)
//module dsp(
//    input  wire        clk,
//    input  wire [15:0] A,
//    input  wire [15:0] B,
//    output reg  [31:0] P
//);

//    reg  [15:0]  reg_A;
//    reg  [15:0]  reg_B;
//    wire [31:0]  mult_result;

//    always @(posedge clk) begin
//        reg_A <= A;
//        reg_B <= B;
//    end

//    assign mult_result = reg_A * reg_B;
//    always @(posedge clk) begin
//        P <= mult_result;
//    end

//endmodule



(* use_dsp = "yes" *) 
module dsp(
    input  wire        clk,
    input  wire [7:0]  A,
    input  wire [7:0]  B,
    output reg  [15:0] P
);

    reg  [7:0]  reg_A;
    reg  [7:0]  reg_B;
    wire [15:0] mult_result;

    always @(posedge clk) begin
        reg_A <= A;
        reg_B <= B;
    end

    assign mult_result = reg_A * reg_B;

    always @(posedge clk) begin
        P <= mult_result;
    end

endmodule



