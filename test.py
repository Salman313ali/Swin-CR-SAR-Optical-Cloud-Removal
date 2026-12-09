import torch

def concatenate_sar_rgb_images(sar_input, rgb_input, dim=1):
    """
    Concatenate SAR and RGB images along a specified dimension.
    
    Parameters:
    - sar_input (torch.Tensor): SAR image tensor with shape [batch_size, 1, height, width]
    - rgb_input (torch.Tensor): RGB image tensor with shape [batch_size, 3, height, width]
    - dim (int, optional): Dimension along which to concatenate. Defaults to 1 (channel dimension).
    
    Returns:
    - torch.Tensor: Concatenated image tensor
    """
    # Ensure inputs are on the same device and have the same batch size
    assert sar_input.device == rgb_input.device, "Inputs must be on the same device"
    assert sar_input.shape[0] == rgb_input.shape[0], "Batch sizes must match"
    
    # Perform concatenation
    concatenated_images = torch.cat([sar_input, rgb_input], dim=dim)
    
    return concatenated_images

# Example usage
def main():
    # Create example SAR and RGB inputs on CUDA
    sar_input = torch.randn(2, 1, 256, 256, device='cuda:0', dtype=torch.float32)
    rgb_input = torch.randn(2, 3, 256, 256, device='cuda:0', dtype=torch.float32)
    
    # Concatenate images
    concatenated_images = concatenate_sar_rgb_images(sar_input, rgb_input)
    
    # Print details of concatenated images
    print("Concatenated Images Shape:", concatenated_images.shape)
    print("Concatenated Images Device:", concatenated_images.device)
    print("Concatenated Images Dtype:", concatenated_images.dtype)

if __name__ == '__main__':
    main()