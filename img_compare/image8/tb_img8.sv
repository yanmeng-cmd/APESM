`timescale 1ns / 1ps

module tb_img8;

  localparam int WIDTH = 8;
  localparam int IMG_SIZE = 512 * 512;
  localparam string INPUT_A_PATH = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image8/car.txt";
  localparam string INPUT_B_PATH = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image8/cars.txt";
  localparam string OUTPUT_PATH  = "/home/yanmeng/vivado/vivado_project/AM_compare/src/img_compare/image8/approx_txt/our_lp.txt";

  logic [WIDTH-1:0] img1_data [0:IMG_SIZE-1];
  logic [WIDTH-1:0] img2_data [0:IMG_SIZE-1];
  logic [WIDTH-1:0] pixel_a;
  logic [WIDTH-1:0] pixel_b;
  logic [15:0] prod;

  int fp_out;

  top_multiplier8_lp inst (
    .A_multiplicand(pixel_a),
    .B_multiplier(pixel_b),
    .final_product(prod)
  );

  initial begin
    fp_out = $fopen(OUTPUT_PATH, "w");
    if (fp_out == 0) begin
      $error("Cannot open result file: %0s", OUTPUT_PATH);
      $finish;
    end

    $readmemh(INPUT_A_PATH, img1_data);
    $readmemh(INPUT_B_PATH, img2_data);

    for (int i = 0; i < IMG_SIZE; i++) begin
      pixel_a = img1_data[i];
      pixel_b = img2_data[i];
      #1;
      $fdisplay(fp_out, "%h", prod);
    end

    $fclose(fp_out);
    $display("Simulation finished. Result written to file.");
    $finish;
  end

endmodule
