import pandas as pd
import os

class RatingReader:
    # Tạo class RatingReader
    def __init__(self, file_path):
        # Hàm __init__ lưu đường dẫn truyền từ bên ngoài
        self.file_path = file_path

    def get_data(self):
        # Hàm dùng để đọc và trả về dữ liệu nếu hợp lệ
        try:
            # Thử khối lệnh có thể sinh ra lỗi nếu có (bên dưới)

            # Dùng pandas đọc dữ liệu csv đầu vào
            data_frame = pd.read_csv(self.file_path, encoding = "latin-1", sep = ",")

            expected_columns = ["userID", "movieID", "rating", "timestamp"]

            # Kiếm tra xem đã đầy đủ dữ liệu hợp lệ chưa
            for col in expected_columns:
                if col not in data_frame.columns:
                    raise ValueError(f"File thiếu cột dữ liệu cần thiết: {col}")
            # Lấy thông tin từ expected_columns, biến mỗi dòng thành 1 tuple, ép kết quả thành list
            ratings_list = list(data_frame[expected_columns].itertuples(index = False, name = None))

            return ratings_list
        except FileNotFoundError:
            print(f"Không tìm thấy file tại đường dẫn '{self.file_path}'")
            return []
        except Exception as e:
            print(f"Có lỗi xảy ra trong quá trình đọc dữ liệu: {e}")
            return []