# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense

import time
#from xml.parsers.expat import model #for para
from torch import autocast
from diffusers import StableDiffusionPipeline

start = time.time()

pipe = StableDiffusionPipeline.from_pretrained(
	"my_model.h5", 
	use_auth_token=True
).to("cuda")

prompt = "dog on moon"
with autocast("cuda"):
    # image = pipe(prompt)["sample"][0]  
    image = pipe(prompt).images[0]

image.save("output10.png")

end = time.time()
print(f"Elapsed time: {end - start:.2f} seconds")

# # Create a simple model
# model = Sequential([
#     Dense(64, activation='relu', input_shape=(32,)),  # Input layer
#     Dense(10, activation='softmax')                   # Output layer
# ])

# # Print the model summary
# model.summary()


# train_dataset = ... 
# print(len(train_dataset))  # This will give the number of samples in your training set

