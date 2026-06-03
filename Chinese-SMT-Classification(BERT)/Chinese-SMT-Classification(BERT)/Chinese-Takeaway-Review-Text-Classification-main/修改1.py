import openpyxl


def modify_first_column(input_file, output_file):
    # 加载Excel文件
    workbook = openpyxl.load_workbook(input_file)

    # 获取第一个工作表
    sheet = workbook.active

    # 遍历第一列的所有单元格（从第一行开始）
    for row in sheet.iter_rows(min_col=1, max_col=1):
        for cell in row:
            if cell.value == 1:
                cell.value = 0
            elif cell.value == 2:
                cell.value = 1
            elif cell.value == 3:
                cell.value = 2

    # 保存修改后的文件
    workbook.save(output_file)
    print(f"文件已修改并保存为: {output_file}")


# 使用示例
input_filename = "D:/python/python-download/pythonProject1/Chinese-SMT-Classification(BERT)/Chinese-Takeaway-Review-Text-Classification-main/dataset/SMT-test2.xlsx"  # 输入文件名
output_filename = "D:/python/python-download/pythonProject1/Chinese-SMT-Classification(BERT)/Chinese-Takeaway-Review-Text-Classification-main/dataset/SMT-test22.xlsx"  # 输出文件名
modify_first_column(input_filename, output_filename)