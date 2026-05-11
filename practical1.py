# Practical - 01
# Implement Object Oriented Programming,
# Exception Handling and File Operations

class StudentManager:

    def __init__(self, filename):
        self.filename = filename

    # Function to add student record
    def add_student(self, name, marks):

        try:
            marks = int(marks)

            # Validation
            if marks < 0 or marks > 100:
                raise ValueError("Marks must be between 0 and 100")

            # File write operation
            with open(self.filename, "a") as f:
                f.write(f"{name},{marks}\n")

            print("Student record added successfully")

        except ValueError as ve:
            print("Input Error :", ve)

        except IOError:
            print("File error occurred while writing")

    # Function to display records
    def display_students(self):

        try:
            with open(self.filename, "r") as f:

                print("\nStudent Records :")

                for line in f:
                    name, marks = line.strip().split(",")

                    print(f"Name : {name}, Marks : {marks}")

        except FileNotFoundError:
            print("No records found. File does not exist.")

        except Exception as e:
            print("Unexpected error :", e)


# ---------------- MAIN PROGRAM ----------------

manager = StudentManager("students1.txt")

while True:

    print("\n1. Add Student")
    print("2. View Students")
    print("3. Exit")

    choice = input("Enter choice : ")

    if choice == "1":

        name = input("Enter student name : ")
        marks = input("Enter marks : ")

        manager.add_student(name, marks)

    elif choice == "2":

        manager.display_students()

    elif choice == "3":

        print("Program exited")
        break

    else:
        print("Invalid choice")