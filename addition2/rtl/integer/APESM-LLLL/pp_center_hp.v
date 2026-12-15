`timescale 1ns / 1ps

// Center partial-product generator for the HP 8x8 multiplier.
module pp_center_hp(
    input wire [7:0] A_multiplicand_center,
    input wire [7:0] B_multiplier_center,
    input wire weight3_carry,
    output wire [3:0] final_first_stage2,
    output wire [3:0] final_second_stage2,
    output wire carry_center_to_high
);

  // LUT outputs and compensation signals for the center region.
  wire [13:0] center_terms;
  wire [3:0] center_err;

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_1 (
      .I0(1'b0),
      .I1(A_multiplicand_center[4]),
      .I2(A_multiplicand_center[3]),
      .I3(B_multiplier_center[0]),
      .I4(B_multiplier_center[1]),
      .I5(1'b1),
      .O5(center_err[0]),
      .O6(center_terms[0])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_2 (
      .I0(A_multiplicand_center[1]),
      .I1(A_multiplicand_center[2]),
      .I2(A_multiplicand_center[3]),
      .I3(B_multiplier_center[2]),
      .I4(B_multiplier_center[3]),
      .I5(1'b1),
      .O5(center_terms[1]),
      .O6(center_terms[2])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000CC00CC00)
  ) center_3 (
      .I0(1'b0),
      .I1(A_multiplicand_center[0]),
      .I2(A_multiplicand_center[1]),
      .I3(B_multiplier_center[4]),
      .I4(B_multiplier_center[5]),
      .I5(1'b1),
      .O5(center_terms[3]),
      .O6(center_terms[4])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_4 (
      .I0(1'b0),
      .I1(A_multiplicand_center[5]),
      .I2(A_multiplicand_center[4]),
      .I3(B_multiplier_center[0]),
      .I4(B_multiplier_center[1]),
      .I5(1'b1),
      .O5(center_err[1]),
      .O6(center_terms[5])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_5 (
      .I0(1'b0),
      .I1(A_multiplicand_center[6]),
      .I2(A_multiplicand_center[5]),
      .I3(B_multiplier_center[0]),
      .I4(B_multiplier_center[1]),
      .I5(1'b1),
      .O5(center_err[2]),
      .O6(center_terms[6])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_6 (
      .I0(A_multiplicand_center[3]),
      .I1(A_multiplicand_center[4]),
      .I2(A_multiplicand_center[5]),
      .I3(B_multiplier_center[2]),
      .I4(B_multiplier_center[3]),
      .I5(1'b1),
      .O5(center_terms[7]),
      .O6(center_terms[8])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000EEAACC00)
  ) center_7 (
      .I0(A_multiplicand_center[1]),
      .I1(A_multiplicand_center[2]),
      .I2(A_multiplicand_center[3]),
      .I3(B_multiplier_center[4]),
      .I4(B_multiplier_center[5]),
      .I5(1'b1),
      .O5(center_terms[9]),
      .O6(center_terms[10])
  );

  LUT6_2 #(
      .INIT(64'hFCCCF000CC00CC00)
  ) center_8 (
      .I0(1'b0),
      .I1(A_multiplicand_center[0]),
      .I2(A_multiplicand_center[1]),
      .I3(B_multiplier_center[6]),
      .I4(B_multiplier_center[7]),
      .I5(1'b1),
      .O5(center_terms[11]),
      .O6(center_terms[12])
  );

  LUT6_2 #(
      .INIT(64'hFCF0CC003CF0CC00)
  ) center_9 (
      .I0(1'b0),
      .I1(A_multiplicand_center[7]),
      .I2(A_multiplicand_center[6]),
      .I3(B_multiplier_center[0]),
      .I4(B_multiplier_center[1]),
      .I5(1'b1),
      .O5(center_err[3]),
      .O6(center_terms[13])
  );

  wire center_carry4;
  wire center_carry5;
  wire center_carry6_1;
  wire center_carry_to_high;

  wire sum4;
  wire sum5;
  wire sum6_1;
  wire sum7_1;
  wire sum7_2;

  // HP encoding compressor (A,B,C,E):
  //   CARRY = (A & (B | C)) | (C & (B | ~E))
  //   SUM   = (A & B & C) | (~A & (B ^ E)) | (~E & ~B & A)
  assign center_carry4 = (center_terms[3] & (center_terms[1] | center_terms[0]))
                       | (center_terms[0] & (center_terms[1] | ~center_err[0]));
  assign sum4 = (center_terms[3] & center_terms[1] & center_terms[0])
              | ((~center_terms[3]) & (center_terms[1] ^ center_err[0]))
              | ((~center_err[0]) & (~center_terms[1]) & center_terms[3]);

  // HP encoding compressor (A,B,C,E):
  //   CARRY = (A & (B | C)) | (C & (B | ~E))
  //   SUM   = (A & B & C) | (~A & (B ^ E)) | (~E & ~B & A)
  assign center_carry5 = (center_terms[4] & (center_terms[2] | center_terms[5]))
                       | (center_terms[5] & (center_terms[2] | ~center_err[1]));
  assign sum5 = (center_terms[4] & center_terms[2] & center_terms[5])
              | ((~center_terms[4]) & (center_terms[2] ^ center_err[1]))
              | ((~center_err[1]) & (~center_terms[2]) & center_terms[4]);

  // HP encoding compressor (A,B,C,E):
  //   CARRY = (A & (B | C)) | (C & (B | ~E))
  //   SUM   = (A & B & C) | (~A & (B ^ E)) | (~E & ~B & A)
  assign center_carry6_1 = (center_terms[9] & (center_terms[7] | center_terms[6]))
                         | (center_terms[6] & (center_terms[7] | ~center_err[2]));
  assign sum6_1 = (center_terms[9] & center_terms[7] & center_terms[6])
                | ((~center_terms[9]) & (center_terms[7] ^ center_err[2]))
                | ((~center_err[2]) & (~center_terms[7]) & center_terms[9]);

  // HP encoding compressor (A,B,C,E):
  //   CARRY = (A & (B | C)) | (C & (B | ~E))
  //   SUM   = (A & B & C) | (~A & (B ^ E)) | (~E & ~B & A)
  assign center_carry_to_high = (center_terms[10] & (center_terms[8] | center_terms[13]))
                              | (center_terms[13] & (center_terms[8] | ~center_err[3]));
  assign sum7_1 = (center_terms[10] & center_terms[8] & center_terms[13])
                | ((~center_terms[10]) & (center_terms[8] ^ center_err[3]))
                | ((~center_err[3]) & (~center_terms[8]) & center_terms[10]);

  // CPA：SUM = A & (B | ~C) + (~A)(B xor C)  WITH CARRY SKIP
  assign sum7_2 = (center_terms[11] & (center_terms[12] | ~center_carry6_1))
                | (~center_terms[11] & (center_carry6_1 ^ center_terms[12]));

  assign final_first_stage2 = {sum7_1, sum6_1, sum5, sum4};
  assign final_second_stage2 = {sum7_2, center_carry5, center_carry4, weight3_carry};
  assign carry_center_to_high = center_carry_to_high;

endmodule
