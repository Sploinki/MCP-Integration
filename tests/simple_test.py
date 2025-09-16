from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def test_openai_connection():
    """Test basic OpenAI connection"""
    try:
        client = OpenAI()

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user",
                 "content": "Say hello and confirm you can access me."}
            ],
            max_tokens=50
        )

        print("✅ OpenAI connection successful!")
        print(f"Response: {response.choices[0].message.content}")
        return True

    except Exception as e:
        print(f"❌ OpenAI connection failed: {e}")
        return False


if __name__ == "__main__":
    test_openai_connection()
