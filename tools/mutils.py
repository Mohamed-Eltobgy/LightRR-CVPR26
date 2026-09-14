import datetime


def get_formatted_time():
    return datetime.datetime.now().strftime('%b%d_%H%M%S_%Y')
