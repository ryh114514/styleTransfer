import os
import shutil
from pathlib import Path

def keep_first_n_images(folder_path, n=1000):
    """
    保留文件夹中的前n张图片，删除其余图片
    
    参数:
        folder_path: 图片文件夹路径
        n: 要保留的图片数量
    """
    # 支持的图片格式
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # 获取所有图片文件
    image_files = []
    folder = Path(folder_path)
    
    for ext in valid_extensions:
        image_files.extend(folder.glob(f'*{ext}'))
        image_files.extend(folder.glob(f'*{ext.upper()}'))
    
    # 按文件名排序
    image_files.sort(key=lambda x: x.name)
    
    # 如果图片数量小于等于n，无需删除
    if len(image_files) <= n:
        print(f"文件夹中只有 {len(image_files)} 张图片，无需删除。")
        return
    
    # 删除第n张之后的图片
    files_to_delete = image_files[n:]
    print(f"准备删除 {len(files_to_delete)} 张图片...")
    
    for file_path in files_to_delete:
        try:
            os.remove(file_path)
            print(f"已删除: {file_path.name}")
        except Exception as e:
            print(f"删除 {file_path.name} 时出错: {e}")
    
    print(f"操作完成！保留了前 {n} 张图片，删除了 {len(files_to_delete)} 张图片。")

# 使用示例
if __name__ == "__main__":
    folder = input("请输入图片文件夹路径: ").strip()
    keep_first_n_images(folder, 1000)
