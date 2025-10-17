import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Define the U-Net generator (same as used in training)
class UNetGenerator(torch.nn.Module):
    def __init__(self, in_channels=1, out_channels=3):
        super(UNetGenerator, self).__init__()

        def down_block(in_channels, out_channels, normalize=True):
            layers = [torch.nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False)]
            if normalize:
                layers.append(torch.nn.BatchNorm2d(out_channels))
            layers.append(torch.nn.LeakyReLU(0.2))
            return torch.nn.Sequential(*layers)

        def up_block(in_channels, out_channels, dropout=0.0):
            layers = [torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
                      torch.nn.BatchNorm2d(out_channels),
                      torch.nn.ReLU(inplace=True)]
            if dropout:
                layers.append(torch.nn.Dropout(dropout))
            return torch.nn.Sequential(*layers)

        self.down1 = down_block(in_channels, 64, normalize=False)
        self.down2 = down_block(64, 128)
        self.down3 = down_block(128, 256)
        self.down4 = down_block(256, 512)
        self.down5 = down_block(512, 512)
        self.down6 = down_block(512, 512)
        self.down7 = down_block(512, 512)
        self.down8 = down_block(512, 512, normalize=False)

        self.up1 = up_block(512, 512, dropout=0.5)
        self.up2 = up_block(1024, 512, dropout=0.5)
        self.up3 = up_block(1024, 512, dropout=0.5)
        self.up4 = up_block(1024, 512)
        self.up5 = up_block(1024, 256)
        self.up6 = up_block(512, 128)
        self.up7 = up_block(256, 64)
        self.up8 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            torch.nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        u1 = self.up1(d8)
        u2 = self.up2(torch.cat([u1, d7], 1))
        u3 = self.up3(torch.cat([u2, d6], 1))
        u4 = self.up4(torch.cat([u3, d5], 1))
        u5 = self.up5(torch.cat([u4, d4], 1))
        u6 = self.up6(torch.cat([u5, d3], 1))
        u7 = self.up7(torch.cat([u6, d2], 1))
        u8 = self.up8(torch.cat([u7, d1], 1))

        return u8

# Load the trained generator model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator = UNetGenerator(in_channels=1, out_channels=3).to(device)
generator.load_state_dict(torch.load('generator_epoch.pth', map_location=device))

# Set the model to evaluation mode
generator.eval()

# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Normalize grayscale image
])

# Function to transform a single image
def transform_image(input_img_path):
    input_img = Image.open(input_img_path).convert('L')  # Convert to grayscale
    input_img = transform(input_img)
    input_img = input_img.unsqueeze(0).to(device)  # Add batch dimension

    # Generate the colorized image
    with torch.no_grad():
        fake_img = generator(input_img)
        fake_img = (fake_img * 0.5) + 0.5  # Rescale to [0, 1]
        fake_img = fake_img.squeeze().permute(1, 2, 0).cpu().numpy()  # Convert to HWC format

    # Convert to PIL Image
    fake_img = (fake_img * 255).astype("uint8")
    return Image.fromarray(fake_img)

# Specify input and output paths
input_image_path = '/media/target/demo5.png'  # Path to the input grayscale SAR image
#output_image_path = '/media/target/out.png'  # Path to save the colorized SAR image

# Transform the image
colorized_img = transform_image(input_image_path)

plt.imshow(colorized_img)
plt.axis('off')
plt.title('Coloured Image')
plt.show()
'''
# Save the colorized image
colorized_img.save(output_image_path)
print(f"Saved colorized image: {output_image_path}")
'''