`timescale 1ns / 1ps

// Exhaustive MED, MRED, and NMED evaluation for the 8x8 multiplier.
// Select the DUT by enabling one instance and leaving the other commented.
module tb_multiplier8;

    reg  [7:0] A;
    reg  [7:0] B;
    wire [15:0] P;

    integer i;
    integer j;
    integer total_cases;
    integer golden;
    integer error;
    longint error_sum;
    real rel_error_sum;

    real MED;
    real MRED;
    real NMED;

    // LP version
//    top_multiplier8_lp dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

    // HP version
     top_multiplier8_hp dut (
         .A_multiplicand(A),
         .B_multiplier  (B),
         .final_product (P)
     );

    initial begin
        error_sum     = 0;
        rel_error_sum = 0.0;
        total_cases   = 0;

        for (i = 0; i < 256; i = i + 1) begin
            for (j = 0; j < 256; j = j + 1) begin
                A = i;
                B = j;
                #1;

                golden = i * j;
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
        end

        MED  = error_sum * 1.0 / total_cases;
        MRED = rel_error_sum / 65536.0;
        NMED = MED / 65025;

        $display("=====================================");
        $display("Mean Error Distance (MED)  = %f", MED);
        $display("Mean Relative Error (MRED) = %f", MRED);
        $display("Normalized MED (NMED)      = %f", NMED);
        $display("=====================================");

        $finish;
    end

endmodule

