`timescale 1ns / 1ps

// Signed INT8 systolic MAC PE: two pipeline stages, II=1.
// Match the upstream exact-PE systolic links and valid-signal protocol.
// Include magnitude extraction and sign restoration in the hardware boundary.
module apesm_mac_pe #(
    parameter USE_HP    = 1,
    parameter ACC_WIDTH = 24,
    parameter ARITH_STAGES = 2
) (
    input  wire                        i_clk,
    input  wire                        rst_n,
    input  wire signed [7:0]           i_data_left,
    input  wire signed [7:0]           i_data_top,
    input  wire                        i_valid_left,
    input  wire                        i_valid_top,
    output reg  signed [7:0]           o_data_right,
    output reg  signed [7:0]           o_data_bottom,
    output reg                         o_valid_right,
    output reg                         o_valid_bottom,
    output reg  signed [ACC_WIDTH-1:0] o_acc
);

    // Stage 1: convert two's complement to magnitudes, multiply, and restore the sign.
    wire        w_sign_left;
    wire        w_sign_top;
    wire        w_prod_sign;
    wire [7:0]  w_abs_left;
    wire [7:0]  w_abs_top;
    wire [15:0] w_uprod;
    wire signed [16:0] w_sprod;

    assign w_sign_left = i_data_left[7];
    assign w_sign_top  = i_data_top[7];
    assign w_prod_sign = w_sign_left ^ w_sign_top;

    // An 8-bit unsigned magnitude can represent abs(-128)=128.
    assign w_abs_left = w_sign_left ? (~i_data_left + 8'd1) : i_data_left;
    assign w_abs_top  = w_sign_top  ? (~i_data_top  + 8'd1) : i_data_top;

    generate
        if (USE_HP != 0) begin : gen_hp
            top_multiplier8_hp u_apesm_hp (
                .A_multiplicand (w_abs_left),
                .B_multiplier   (w_abs_top),
                .final_product  (w_uprod)
            );
        end else begin : gen_lp
            top_multiplier8_lp u_apesm_lp (
                .A_multiplicand (w_abs_left),
                .B_multiplier   (w_abs_top),
                .final_product  (w_uprod)
            );
        end
    endgenerate

    assign w_sprod = w_prod_sign ? (-$signed({1'b0, w_uprod})) : $signed({1'b0, w_uprod});

    // Stage 1 registers: latch the signed product and forwarded systolic signals.
    reg signed [16:0] r_prod_s1;
    reg signed [7:0]  r_data_right_s1;
    reg signed [7:0]  r_data_bottom_s1;
    reg               r_valid_right_s1;
    reg               r_valid_bottom_s1;

    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            r_prod_s1         <= 17'sd0;
            r_data_right_s1   <= 8'sd0;
            r_data_bottom_s1  <= 8'sd0;
            r_valid_right_s1  <= 1'b0;
            r_valid_bottom_s1 <= 1'b0;
        end else begin
            r_prod_s1         <= w_sprod;
            r_data_right_s1   <= i_data_left;
            r_data_bottom_s1  <= i_data_top;
            r_valid_right_s1  <= i_valid_left;
            r_valid_bottom_s1 <= i_valid_top;
        end
    end

    // Optional third arithmetic stage; forwarding remains exactly two cycles.
    reg signed [16:0] r_prod_s2;
    reg r_product_valid_s2;
    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin r_prod_s2 <= 0; r_product_valid_s2 <= 0; end
        else begin
            r_prod_s2 <= r_prod_s1;
            r_product_valid_s2 <= r_valid_right_s1 && r_valid_bottom_s1;
        end
    end
    wire signed [16:0] selected_product = ARITH_STAGES == 3 ? r_prod_s2 : r_prod_s1;
    wire selected_valid = ARITH_STAGES == 3 ? r_product_valid_s2 : (r_valid_right_s1 && r_valid_bottom_s1);
    // Accumulate; data/valid forwarding is independent of arithmetic latency.
    wire signed [ACC_WIDTH-1:0] w_sprod_ext;
    assign w_sprod_ext = {{(ACC_WIDTH-17){selected_product[16]}}, selected_product};

    always @(posedge i_clk or negedge rst_n) begin
        if (!rst_n) begin
            o_acc          <= {ACC_WIDTH{1'b0}};
            o_data_right   <= 8'sd0;
            o_data_bottom  <= 8'sd0;
            o_valid_right  <= 1'b0;
            o_valid_bottom <= 1'b0;
        end else begin
            if (selected_valid) begin
                o_acc <= o_acc + w_sprod_ext;
            end
            o_data_right   <= r_data_right_s1;
            o_data_bottom  <= r_data_bottom_s1;
            o_valid_right  <= r_valid_right_s1;
            o_valid_bottom <= r_valid_bottom_s1;
        end
    end

endmodule

module apesm_mac_pe_hp (
    input  wire               i_clk,
    input  wire               rst_n,
    input  wire signed [7:0]  i_data_left,
    input  wire signed [7:0]  i_data_top,
    input  wire               i_valid_left,
    input  wire               i_valid_top,
    output wire signed [7:0]  o_data_right,
    output wire signed [7:0]  o_data_bottom,
    output wire               o_valid_right,
    output wire               o_valid_bottom,
    output wire signed [23:0] o_acc
);
    apesm_mac_pe #(.USE_HP(1), .ACC_WIDTH(24)) u_pe_hp (
        .i_clk          (i_clk),
        .rst_n          (rst_n),
        .i_data_left    (i_data_left),
        .i_data_top     (i_data_top),
        .i_valid_left   (i_valid_left),
        .i_valid_top    (i_valid_top),
        .o_data_right   (o_data_right),
        .o_data_bottom  (o_data_bottom),
        .o_valid_right  (o_valid_right),
        .o_valid_bottom (o_valid_bottom),
        .o_acc          (o_acc)
    );
endmodule

module apesm_mac_pe_lp (
    input  wire               i_clk,
    input  wire               rst_n,
    input  wire signed [7:0]  i_data_left,
    input  wire signed [7:0]  i_data_top,
    input  wire               i_valid_left,
    input  wire               i_valid_top,
    output wire signed [7:0]  o_data_right,
    output wire signed [7:0]  o_data_bottom,
    output wire               o_valid_right,
    output wire               o_valid_bottom,
    output wire signed [23:0] o_acc
);
    apesm_mac_pe #(.USE_HP(0), .ACC_WIDTH(24)) u_pe_lp (
        .i_clk          (i_clk),
        .rst_n          (rst_n),
        .i_data_left    (i_data_left),
        .i_data_top     (i_data_top),
        .i_valid_left   (i_valid_left),
        .i_valid_top    (i_valid_top),
        .o_data_right   (o_data_right),
        .o_data_bottom  (o_data_bottom),
        .o_valid_right  (o_valid_right),
        .o_valid_bottom (o_valid_bottom),
        .o_acc          (o_acc)
    );
endmodule

