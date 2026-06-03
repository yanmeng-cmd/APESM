`timescale 1ns / 1ps

// Random MED, MRED, and NMED evaluation for the 16x16 multiplier.
// Select the DUT by enabling one instance and leaving the others commented.
module tb_multiplier16;

    reg  [15:0] A;
    reg  [15:0] B;
    wire [31:0] P;

    integer i;
    integer total_cases;
    integer unsigned seed;
    longint unsigned golden;
    longint error;
    longint error_sum;
    real rel_error_sum;

    real MED;
    real MRED;
    real NMED;

    localparam integer SAMPLE_COUNT = 1000000;

    // LP + LP + LP + LP
    multiplier16_llll dut (
        .A_multiplicand(A),
        .B_multiplier  (B),
        .final_product (P)
    );

    // HP + LP + LP + LP
//    multiplier16_hlll dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

    // HP + HP + LP + LP
//    multiplier16_hhll dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

      //HP + HP + HP + LP
//    multiplier16_hhhl dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

      // HP + HP + HP + HP
//    multiplier16_hhhh dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );


    initial begin
        error_sum     = 0;
        rel_error_sum = 0.0;
        total_cases   = 0;
        seed          = 32'h1;

        for (i = 0; i < SAMPLE_COUNT; i = i + 1) begin
            A = $random(seed);
            B = $random(seed);
            #1;

            golden = A * B;
            error  = golden - P;

            if (error < 0) begin
                error = -error;
            end

            error_sum = error_sum + error;

            if (golden != 0) begin
                rel_error_sum = rel_error_sum + (error * 1.0 / golden);
            end

            total_cases = total_cases + 1;
        end

        MED  = error_sum * 1.0 / total_cases;
        MRED = rel_error_sum / total_cases;
        NMED = MED / 4294836225.0; // (2^16 - 1) * (2^16 - 1)

        $display("=====================================");
        $display("Mean Error Distance (MED)  = %f", MED);
        $display("Mean Relative Error (MRED) = %f", MRED);
        $display("Normalized MED (NMED)      = %f", NMED);
        $display("=====================================");

        $finish;
    end

endmodule
