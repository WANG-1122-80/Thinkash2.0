"""
检查依赖包
"""

import subprocess
import sys
import pkg_resources

def check_requirements():
    """检查requirements.txt中的包"""
    try:
        with open('requirements.txt', 'r') as f:
            requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

        print("检查依赖包...")
        missing_packages = []

        for req in requirements:
            try:
                # 解析包名（移除版本号）
                if '>=' in req:
                    pkg_name = req.split('>=')[0]
                elif '==' in req:
                    pkg_name = req.split('==')[0]
                else:
                    pkg_name = req

                pkg_resources.require(pkg_name)
                print(f"✓ {pkg_name}")
            except pkg_resources.DistributionNotFound:
                missing_packages.append(req)
                print(f"✗ {req}")
            except pkg_resources.VersionConflict:
                print(f"⚠ {req} (版本冲突)")
            except Exception as e:
                print(f"? {req} (检查错误: {e})")

        if missing_packages:
            print(f"\n缺少 {len(missing_packages)} 个包:")
            for pkg in missing_packages:
                print(f"  {pkg}")

            response = input("\n是否安装缺失的包？(y/n): ")
            if response.lower() == 'y':
                subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
        else:
            print("\n所有依赖包都已安装！")

    except FileNotFoundError:
        print("找不到 requirements.txt 文件")
    except Exception as e:
        print(f"检查依赖时出错: {e}")

if __name__ == "__main__":
    check_requirements()