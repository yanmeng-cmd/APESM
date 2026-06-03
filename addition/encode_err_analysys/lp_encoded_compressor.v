`timescale 1ns / 1ps

// Low-precision encoded compressor aligned with the original lp2_compressor logic.
module lp_encoded_compressor (
    input  wire a,
    input  wire b,
    input  wire c,
    input  wire d,
    input  wire e,
    input  wire f,
    output wire carry,
    output wire sum
);
    wire carry_pre;
    wire sum_pre;
    wire pp_leave;
    wire err;

    assign carry_pre = a | b;
    assign sum_pre   = c | d;
    assign pp_leave  = e | f;
    assign err       = a ^ b;

    assign carry = carry_pre | (pp_leave & sum_pre);
    assign sum   = pp_leave & sum_pre & carry_pre
                 | (~pp_leave) & (sum_pre ^ err);
endmodule
