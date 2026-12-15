"""Load and validate the per-channel UINT8 MobileNet APESM-LP checkpoint."""
from pathlib import Path
import hashlib
import torch
from .perchannel_model import MobileSSD
from .perchannel_cuda import convolution_pc
from .kernels import CpuConvolution


def load(path, baseline, kernel, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if hashlib.sha256(Path(baseline).read_bytes()).hexdigest() != payload['initial_sha256']:
        raise ValueError("The checkpoint requires its original graph.")
    model = MobileSSD(baseline).to(device).eval()
    model.load_state_dict(payload['model'], strict=True)
    if len(payload['quantization']) != 47:
        raise ValueError("Expected per-channel parameters for all 47 convolutions.")
    for layer, (sw, sb, quant, zero) in zip(model.layers, payload['quantization'], strict=True):
        layer.sw, layer.sb, layer.quant, layer.zw = sw, sb, quant, zero
    scalar = kernel.convolution

    def dispatch(x, w, b, table, shape, depthwise, quant, lp, **options):
        function = convolution_pc if torch.is_tensor(quant[3]) else scalar
        return function(x, w, b, table, shape, depthwise, quant, lp, **options)

    kernel.convolution = dispatch
    table_hash = hashlib.sha256(kernel.table.cpu().numpy().astype('<u2').tobytes()).hexdigest()
    if table_hash != payload['lp_sha256']:
        raise ValueError("The original APESM-LP table does not match.")
    return model


@torch.inference_mode()
def check(model, kernel, pixels, table):
    """Check two output channels of every layer against independent CPU arithmetic."""
    values = model(pixels, kernel, lp=True, capture=True)
    cpu = CpuConvolution(table, 2)
    checked = 0
    for layer in model.layers:
        x = values[layer.source].cpu().contiguous()
        w, b = layer.quantized_weights()
        w, b = w.cpu(), b.cpu()
        quant = layer.quant
        for channel in sorted({0, layer.geometry[5] - 1}):
            dims = [len(x), *layer.geometry]
            dims[6] = 1
            if layer.depthwise:
                dims[3] = 1
                xi = x[..., channel:channel + 1].contiguous()
                wi = w[..., channel:channel + 1].contiguous()
            else:
                xi = x
                wi = w[channel:channel + 1].contiguous()
            q = (quant[0], quant[1], quant[2], int(quant[3][channel]),
                 int(quant[4][channel]), quant[5], quant[6])
            actual = cpu(xi, wi, b[channel:channel + 1], dims, layer.depthwise, q, True)
            torch.testing.assert_close(actual, values[layer.output][..., channel:channel + 1].cpu(), rtol=0, atol=0)
            checked += 1
    return {'checked_channels': checked, 'checked_layers': 47, 'integer_outputs_match': True}
