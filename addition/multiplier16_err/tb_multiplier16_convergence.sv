`timescale 1ns / 1ps

// This testbench keeps the original random-input evaluation logic,
// and records the error metrics at several checkpoint sample sizes:
// 100k, 1M, 2M, 5M, 10M

module tb_multiplier16_convergence;

    reg  [15:0] A;
    reg  [15:0] B;
    wire [31:0] P;

    integer i;
    integer total_cases;
    integer unsigned seed;
    integer file_out;
    integer checkpoint_idx;
    integer checkpoint_counts [0:4];

    longint unsigned golden;
    longint error;
    longint error_sum;
    real rel_error_sum;

    real MED;
    real MRED;
    real NMED;

    real med_at_checkpoint [0:4];
    real mred_at_checkpoint [0:4];
    real nmed_at_checkpoint [0:4];

    localparam integer SAMPLE_COUNT = 10000000;
    localparam integer CHECKPOINT_NUM = 5;

    // LP + LP + LP + LP
//    multiplier16_llll dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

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

    // HP + HP + HP + LP
//    multiplier16_hhhl dut (
//        .A_multiplicand(A),
//        .B_multiplier  (B),
//        .final_product (P)
//    );

    // HP + HP + HP + HP
    multiplier16_hhhh dut (
        .A_multiplicand(A),
        .B_multiplier  (B),
        .final_product (P)
    );

    initial begin
        checkpoint_counts[0] = 100000;
        checkpoint_counts[1] = 1000000;
        checkpoint_counts[2] = 2000000;
        checkpoint_counts[3] = 5000000;
        checkpoint_counts[4] = 10000000;
    end

    initial begin
        error_sum      = 0;
        rel_error_sum  = 0.0;
        total_cases    = 0;
        seed           = 32'h1;
        checkpoint_idx  = 0;

        for (i = 0; i < CHECKPOINT_NUM; i = i + 1) begin
            med_at_checkpoint[i]  = 0.0;
            mred_at_checkpoint[i] = 0.0;
            nmed_at_checkpoint[i] = 0.0;
        end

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

            if (checkpoint_idx < CHECKPOINT_NUM && total_cases == checkpoint_counts[checkpoint_idx]) begin
                MED  = error_sum * 1.0 / total_cases;
                MRED = rel_error_sum / total_cases;
                NMED = MED / 4294836225.0; // (2^16 - 1) * (2^16 - 1)

                med_at_checkpoint[checkpoint_idx]  = MED;
                mred_at_checkpoint[checkpoint_idx] = MRED;
                nmed_at_checkpoint[checkpoint_idx] = NMED;
                checkpoint_idx = checkpoint_idx + 1;
            end
        end

        MED  = error_sum * 1.0 / total_cases;
        MRED = rel_error_sum / total_cases;
        NMED = MED / 4294836225.0;

//        file_out = $fopen("/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/multiplier16_err/convergence_llll.txt", "w");
//        file_out = $fopen("/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/multiplier16_err/convergence_hlll.txt", "w");
//        file_out = $fopen("/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/multiplier16_err/convergence_hhll.txt", "w");
//        file_out = $fopen("/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/multiplier16_err/convergence_hhhl.txt", "w");
        file_out = $fopen("/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/multiplier16_err/convergence_hhhh.txt", "w");
        
        if (file_out != 0) begin
            $fdisplay(file_out, "SampleCount MED MRED NMED");
            for (i = 0; i < CHECKPOINT_NUM; i = i + 1) begin
                $fdisplay(file_out, "%0d %f %f %f", checkpoint_counts[i], med_at_checkpoint[i], mred_at_checkpoint[i], nmed_at_checkpoint[i]);
            end
            $fdisplay(file_out, "Final %0d %f %f %f", total_cases, MED, MRED, NMED);
            $fclose(file_out);
        end

        $display("=====================================");
        $display("Final sample count = %0d", total_cases);
        $display("MED  = %f", MED);
        $display("MRED = %f", MRED);
        $display("NMED = %f", NMED);
        $display("=====================================");

        $finish;
    end

endmodule
