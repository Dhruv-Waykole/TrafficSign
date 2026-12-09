from torch import nn

class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            #first convolutional layer

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            #second convolutional layer
 
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 43),
        )
    def forward(self, images):
            features = self.features(images)
            return self.classifier(features)    
