from utils import helper_function, format_output
from models import BaseModel, UserModel

def main():
    data = helper_function("test")
    user = UserModel("Alice", "alice@example.com")
    result = user.validate()
    output = format_output(result)
    return output

if __name__ == "__main__":
    main()
