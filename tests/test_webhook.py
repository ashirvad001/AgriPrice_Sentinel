"""Manual local webhook check. Run this file directly to send requests."""
import os
import urllib.request, urllib.parse, urllib.error


def main():
    sender = os.environ["TWILIO_TEST_RECIPIENT"]
    queries = ["wheat Amritsar", "subscribe wheat Amritsar", "history wheat Amritsar"]
    for q in queries:
        print(f"\n--- Testing: {q} ---")
        data = urllib.parse.urlencode({"From": sender, "Body": q}).encode("utf-8")
        req = urllib.request.Request('http://localhost:8000/api/v1/whatsapp/webhook', data=data, method='POST')
        try:
            response = urllib.request.urlopen(req)
            print("SUCCESS:\n")
            print(response.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            print(f"FAILED (HTTP {e.code}):\n")
            print(e.read().decode('utf-8'))
        except Exception as e:
            print(e)


if __name__ == "__main__":
    main()
