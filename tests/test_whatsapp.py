"""Manual sandbox check. Running this file directly sends a WhatsApp message."""
import os
from twilio.rest import Client


def main():
    client = Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])
    message = client.messages.create(
        from_=os.environ["TWILIO_TEST_SENDER"],
        content_sid=os.environ["TWILIO_TEMPLATE_SID"],
        content_variables='{"1":"12/1","2":"3pm"}',
        to=os.environ["TWILIO_TEST_RECIPIENT"],
    )
    print(f"Twilio accepted the request with status {message.status}")


if __name__ == "__main__":
    main()
