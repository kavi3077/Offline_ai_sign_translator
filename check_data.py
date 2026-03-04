import numpy as np

# Load your class file
data = np.load(r"C:\Users\HP\Desktop\AISLT\dataset\HELLO.npy", allow_pickle=True)  # replace with your file path

# Check the shape / length
print("Number of samples saved:", len(data))

# Optional: check the shape of one sample
print("Shape of one sample:", data[0].shape)