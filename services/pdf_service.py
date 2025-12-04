import os
import requests
import zipfile
import io


class PDFService:
    """
    调用 MinerU 云服务解析 PDF
    """

    def __init__(self, token=None):
        self.token = token or os.getenv("MINERU_API_TOKEN")
        if not self.token:
            raise ValueError("请在 .env 文件中配置 MINERU_API_TOKEN")
        self.base_url = "https://mineru.net/api/v4/extract"

    def parse_pdf(self, pdf_url: str) -> dict:
        """
        提交 PDF 解析任务，并返回解析结果
        """
        # 1️⃣ 提交任务
        submit_url = f"{self.base_url}/task"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        data = {"url": pdf_url, "model_version": "vlm"}
        res = requests.post(submit_url, headers=headers, json=data)
        res.raise_for_status()
        task_id = res.json()["data"]["task_id"]
        print(f"📤 提交 PDF 任务 ID: {task_id}")

        # 2️⃣ 轮询任务状态
        status_url = f"{self.base_url}/task/{task_id}"
        while True:
            status_res = requests.get(status_url, headers=headers)
            status_res.raise_for_status()
            status_data = status_res.json()["data"]
            state = status_data["status"]
            if state == "finished":
                break
            elif state == "failed":
                raise RuntimeError("PDF 解析失败")

        # 3️⃣ 下载结果 ZIP
        zip_url = status_data.get("download_url")
        zip_res = requests.get(zip_url)
        zip_res.raise_for_status()
        zip_file = zipfile.ZipFile(io.BytesIO(zip_res.content))
        zip_file.extractall("data/pdf_results")

        # 4️⃣ 统计结果
        markdown_files = [
            f"data/pdf_results/{name}"
            for name in zip_file.namelist()
            if name.endswith(".md")
        ]
        tables_count = len(
            [name for name in zip_file.namelist() if name.endswith(".csv")]
        )
        images_count = len(
            [
                name
                for name in zip_file.namelist()
                if name.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
        )
        total_text_length = sum(
            len(open(md, "r", encoding="utf-8").read()) for md in markdown_files
        )

        return {
            "task_id": task_id,
            "markdown_files": markdown_files,
            "tables_count": tables_count,
            "images_count": images_count,
            "text_length": total_text_length,
        }
