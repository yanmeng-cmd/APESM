`timescale 1ns / 1ps

// High-precision encoded compressor aligned with the original lp1_compressor logic.
module hp_encoded_compressor (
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

    assign carry = pp_leave & (sum_pre | carry_pre)
                 | carry_pre & (sum_pre | ~err);

    assign sum   = pp_leave & sum_pre & carry_pre
                 | (~pp_leave) & (sum_pre ^ err)
                 | (~err & ~sum_pre & pp_leave);
endmodule
