`timescale 1ns / 1ps

module tb_encoded_compressor_err;

    reg a;
    reg b;
    reg c;
    reg d;
    reg e;
    reg f;

    wire carry;
    wire sum;

    // ------------------------------------------------------------
    // HP test
    // ------------------------------------------------------------
//    hp_encoded_compressor u_hp_encoded_compressor (
//        .a(a),
//        .b(b),
//        .c(c),
//        .d(d),
//        .e(e),
//        .f(f),
//        .carry(carry),
//        .sum(sum)
//    );

    // ------------------------------------------------------------
    // LP test
    // ------------------------------------------------------------
    lp_encoded_compressor u_lp_encoded_compressor (
        .a(a),
        .b(b),
        .c(c),
        .d(d),
        .e(e),
        .f(f),
        .carry(carry),
        .sum(sum)
    );

    integer file_in;
    integer file_out;
    integer scan_r;
    integer total_cases;
    integer error_count;
    integer abs_error_sum;
    integer golden;
    integer approx;
    integer error;
    integer ed_hist [0:6];

    real ER;
    real MED;

    string stimulus_file;
    string metrics_file;

    function automatic integer exact_compact_value_5;
        input bit ia;
        input bit ib;
        input bit ic;
        input bit id;
        input bit ie;
        begin
            exact_compact_value_5 = ia + ib + ic + id + ie;
        end
    endfunction

    function automatic integer exact_compact_value_6;
        input bit ia;
        input bit ib;
        input bit ic;
        input bit id;
        input bit ie;
        input bit iff_in;
        begin
            exact_compact_value_6 = ia + ib + ic + id + ie + iff_in;
        end
    endfunction

    function automatic integer approx_compact_value;
        input bit c_out;
        input bit s_out;
        begin
            approx_compact_value = (c_out << 1) | s_out;
        end
    endfunction

    initial begin
        if (!$value$plusargs("STIM=%s", stimulus_file)) begin
            // 5-bit uniform stimulus file
             stimulus_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/input_dist/u5.txt";

            // 6-bit uniform stimulus file
//             stimulus_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/input_dist/u6.txt";


            // 5-bit gaussian stimulus file
//             stimulus_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/input_dist/g5.txt";

            // 6-bit gaussian stimulus file
//            stimulus_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/input_dist/g6.txt";

        end

        if (!$value$plusargs("OUT=%s", metrics_file)) begin
        
            // 5-bit HP uniform metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/hp_u5.txt";

            // 6-bit HP uniform metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/hp_u6.txt";


            // 5-bit HP gaussian metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/hp_g5.txt";

            // 6-bit HP gaussian metrics file
//            metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/hp_g6.txt";
            
            
            

            // 5-bit LP uniform metrics file
             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/lp_u5.txt";

            // 6-bit LP uniform metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/lp_u6.txt";


            // 5-bit LP gaussian metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/lp_g5.txt";

            // 6-bit LP gaussian metrics file
//             metrics_file = "/home/yanmeng/vivado/vivado_project/AM_compare/src/addition/encode_err_analysys/output_dist/lp_g6.txt";
        end

        total_cases    = 0;
        error_count    = 0;
        abs_error_sum  = 0;
        for (integer i = 0; i <= 6; i = i + 1) begin
            ed_hist[i] = 0;
        end

        file_in = $fopen(stimulus_file, "r");
        if (file_in == 0) begin
            $display("Error: cannot open stimulus file %s", stimulus_file);
            $finish;
        end

        while (!$feof(file_in)) begin
            // 5-bit stimulus file
            scan_r = $fscanf(file_in, "%b %b %b %b %b\n", a, b, c, d, e);
            if (scan_r != 5) begin
                continue;
            end
            f = 1'b0;

            // 6-bit stimulus file
//            scan_r = $fscanf(file_in, "%b %b %b %b %b %b\n", a, b, c, d, e, f);
//            if (scan_r != 6) begin
//                continue;
//            end

            #1;

            golden = exact_compact_value_6(a, b, c, d, e, f);
            approx  = approx_compact_value(carry, sum);

            error = golden - approx;
            if (error != 0) begin
                error_count = error_count + 1;
            end

            if (error < 0) begin
                error = -error;
            end

            abs_error_sum = abs_error_sum + error;
            if (error <= 6) begin
                ed_hist[error] = ed_hist[error] + 1;
            end

            total_cases = total_cases + 1;
        end

        $fclose(file_in);

        ER  = error_count * 1.0 / total_cases;
        MED = abs_error_sum * 1.0 / total_cases;		

        $display("=====================================");
        $display("Total cases   = %0d", total_cases);
        $display("ER=%f MED=%f", ER, MED);
        $display("=====================================");

        file_out = $fopen(metrics_file, "w");
        if (file_out != 0) begin
            $fdisplay(file_out, "=====================================");
            $fdisplay(file_out, "Total cases   = %0d", total_cases);
            $fdisplay(file_out, "ER=%f MED=%f", ER, MED);
            $fdisplay(file_out, "ED histogram:");
            for (integer j = 0; j <= 6; j = j + 1) begin
                $fdisplay(file_out, "ED=%0d count=%0d", j, ed_hist[j]);
            end
            $fdisplay(file_out, "=====================================");
            $fclose(file_out);
        end

        $finish;
    end

endmodule
