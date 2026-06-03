`timescale 1ns / 1ps

// 16x16 tiled multiplier using {HP, HP, LP, LP} 8x8 blocks.
module multiplier16_hhll (
    input  wire [15:0] A_multiplicand,
    input  wire [15:0] B_multiplier,
    output wire [31:0] final_product
);

    wire [7:0] Ah = A_multiplicand[15:8];
    wire [7:0] Al = A_multiplicand[7:0];
    wire [7:0] Bh = B_multiplier[15:8];
    wire [7:0] Bl = B_multiplier[7:0];

    wire [15:0] P_low;
    wire [15:0] P_mid1;
    wire [15:0] P_mid2;
    wire [15:0] P_high;

    top_multiplier8_lp u_mul_low_low (
        .A_multiplicand(Al),
        .B_multiplier  (Bl),
        .final_product (P_low)
    );

    top_multiplier8_lp u_mul_low_high (
        .A_multiplicand(Al),
        .B_multiplier  (Bh),
        .final_product (P_mid1)
    );

    top_multiplier8_hp u_mul_high_low (
        .A_multiplicand(Ah),
        .B_multiplier  (Bl),
        .final_product (P_mid2)
    );

    top_multiplier8_hp u_mul_high_high (
        .A_multiplicand(Ah),
        .B_multiplier  (Bh),
        .final_product (P_high)
    );

    wire [31:0] P_high_shifted = {P_high, 16'b0};
    wire [31:0] P_mid1_shifted = {8'b0, P_mid1, 8'b0};
    wire [31:0] P_mid2_shifted = {8'b0, P_mid2, 8'b0};
    wire [31:0] P_low_extended = {16'b0, P_low};
    wire [31:0] mid_sum        = P_mid1_shifted + P_mid2_shifted;

    assign final_product = P_high_shifted + mid_sum + P_low_extended;

endmodule
