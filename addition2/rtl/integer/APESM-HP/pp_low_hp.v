`timescale 1ns / 1ps

// Low-weight partial-product generator for the HP 8x8 multiplier.
module pp_low_hp (
    input wire [3:0] A_multiplicand_low,
    input wire [3:0] B_multiplier_low,
    
    output wire [3:0] final_first_stage1,  
    output wire weight3_carry         
);
    wire [3:0] low_terms;

    LUT6_2 #(
        .INIT(64'hFCCCF000C0C0C0C0)
  ) low_1 (
      .I0(1'b0),
      .I1(A_multiplicand_low[0]),
      .I2(B_multiplier_low[0]),
      .I3(A_multiplicand_low[1]),
      .I4(B_multiplier_low[1]),
      .I5(1'b1),
      .O5(low_terms[0]),
      .O6(low_terms[1])
    );

    LUT6 #(
        .INIT(64'hFEEEFAAAFCCCF000)
    ) low_2 (
        .I0(A_multiplicand_low[0]),
        .I1(A_multiplicand_low[1]),
        .I2(A_multiplicand_low[2]),
        .I3(B_multiplier_low[0]),
        .I4(B_multiplier_low[1]),
        .I5(B_multiplier_low[2]),
        .O (low_terms[2])
    );

    LUT6 #(
        .INIT(64'hFEEEFAAAFCCCF000)
    ) low_3 (
        .I0(A_multiplicand_low[1]),
        .I1(A_multiplicand_low[2]),
        .I2(A_multiplicand_low[3]),
        .I3(B_multiplier_low[0]),
        .I4(B_multiplier_low[1]),
        .I5(B_multiplier_low[2]),
        .O (low_terms[3])
    );

    LUT6 #(
        .INIT(64'hE888A000C0000000)
    ) low_4 (
        .I0(A_multiplicand_low[1]),
        .I1(A_multiplicand_low[2]),
        .I2(A_multiplicand_low[3]),
        .I3(B_multiplier_low[0]),
        .I4(B_multiplier_low[1]),
        .I5(B_multiplier_low[2]),
        .O (weight3_carry)
    );

    assign final_first_stage1 = low_terms;

endmodule
