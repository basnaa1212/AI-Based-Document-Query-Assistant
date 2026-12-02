import pdfplumber


def extract_text(uploaded_file):

    file_name = uploaded_file.name
    file_type = file_name.lower().split(".")[-1]

    result = {
        "status": "success",
        "file_name": file_name,
        "file_type": file_type,
        "total_pages": 0,
        "pages": [],
        "messages": []
    }

    # Maximum file size: 20 MB
    max_file_size = 20 * 1024 * 1024

    # Maximum PDF pages: 100
    max_pdf_pages = 100

    try:

        # CHECK FILE SIZE

        if uploaded_file.size > max_file_size:
            result["status"] = "error"
            result["messages"].append(
                "File size exceeds the 20 MB limit."
            )
            return result

        if uploaded_file.size == 0:
            result["status"] = "error"
            result["messages"].append(
                "The uploaded file is empty."
            )
            return result

        # PDF PROCESSING

        if file_type == "pdf":

            uploaded_file.seek(0)

            with pdfplumber.open(uploaded_file) as pdf:

                result["total_pages"] = len(pdf.pages)

                print(
                    "TOTAL PDF PAGES:",
                    result["total_pages"]
                )

                if result["total_pages"] > max_pdf_pages:
                    result["status"] = "error"
                    result["messages"].append(
                        "PDF exceeds the maximum limit of 100 pages."
                    )
                    return result

                if result["total_pages"] == 0:
                    result["status"] = "error"
                    result["messages"].append(
                        "The PDF file contains no pages."
                    )
                    return result

                # EXTRACT ALL PAGES

                for page_number, page in enumerate(
                    pdf.pages,
                    start=1
                ):

                    page_text = page.extract_text()

                    if page_text and page_text.strip():

                        result["pages"].append({
                            "page_number": page_number,
                            "text": page_text,
                            "status": "extracted"
                        })

                    else:

                        if page.images:
                            status = "ocr_required"
                            message = (
                                f"Page {page_number}: Image-only page. "
                                "OCR is required."
                            )

                        else:
                            status = "no_text"
                            message = (
                                f"Page {page_number}: "
                                "No extractable text found."
                            )

                        result["pages"].append({
                            "page_number": page_number,
                            "text": "",
                            "status": status
                        })

                        result["messages"].append(message)

        # TXT PROCESSING

        elif file_type == "txt":

            uploaded_file.seek(0)

            text = uploaded_file.read().decode("utf-8-sig")

            if not text.strip():
                result["status"] = "error"
                result["messages"].append(
                    "The TXT file contains no text."
                )
                return result

            result["total_pages"] = 1

            result["pages"].append({
                "page_number": None,
                "text": text,
                "status": "extracted"
            })

        # UNSUPPORTED FILE

        else:

            result["status"] = "error"
            result["messages"].append(
                "Unsupported file format. "
                "Please upload a PDF or TXT file."
            )

    except Exception as error:

        result["status"] = "error"
        result["messages"].append(
            f"Unable to read this file: {str(error)}"
        )

    return result