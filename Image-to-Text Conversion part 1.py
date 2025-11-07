import requests

API_TOKEN = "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"
headers = {"Authorization": f"Bearer {API_TOKEN}"}


IMAGE_CAPTION_MODEL = "nlpconnect/vit-gpt2-image-captioning"
GPT2_MODEL = "gpt2"


def generate_caption(image_path):
    with open(image_path, "rb") as f:
        data = f.read()
    response = requests.post(
        f"https://api-inference.huggingface.co/models/{IMAGE_CAPTION_MODEL}",
        headers=headers,
        data=data
    )
    if response.status_code != 200:
        raise Exception(f"Error: {response.status_code} - {response.text}")
    result = response.json()
    caption = result[0]["generated_text"]
    return caption

def modify_caption(caption, mode):
    if mode == "truncate":
        prompt = f"Short caption: {caption}"
    elif mode == "expand":
        prompt = f"Write a detailed 30-word description of: {caption}"
    elif mode == "summarize":
        prompt = f"Write a concise 50-word summary of: {caption}"
    else:
        raise ValueError("Invalid mode. Choose 'truncate', 'expand', or 'summarize'.")

    response = requests.post(
        f"https://api-inference.huggingface.co/models/{GPT2_MODEL}",
        headers=headers,
        json={"inputs": prompt}
    )
    if response.status_code != 200:
        raise Exception(f"Error: {response.status_code} - {response.text}")
    result = response.json()
    new_caption = result[0]["generated_text"]
    return new_caption


def main():
    print("🖼️ Image-to-Text Conversion Project (Part 1)")
    image_path = input("Enter the path to your image file: ").strip()

    print("\nGenerating caption...")
    caption = generate_caption(image_path)
    print("\nOriginal Caption:")
    print(caption)

    print("\nChoose an option:")
    print("1. Truncate (short caption)")
    print("2. Expand (30-word description)")
    print("3. Summarize (50-word summary)")

    choice = input("Enter 1, 2, or 3: ").strip()

    mode_map = {"1": "truncate", "2": "expand", "3": "summarize"}
    mode = mode_map.get(choice, "truncate")

    print(f"\nGenerating {mode} version...")
    modified_caption = modify_caption(caption, mode)
    print("\nModified Caption:")
    print(modified_caption)

if __name__ == "__main__":
    main()
