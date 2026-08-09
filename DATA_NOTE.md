# Data Note

- Churn source: [Netflix Customer Churn dataset](https://www.kaggle.com/datasets/abdulwadood11220/netflix-customer-churn-dataset), described by its publisher as **synthetically generated**, 5,000 rows, 14 engineered fields, licence **CC BY-SA 4.0**.
- Review source: [Netflix Reviews — Google Play](https://www.kaggle.com/datasets/ashishkumarak/netflix-reviews-playstore-daily-updated), licence **CC BY-NC-SA 4.0**. The local snapshot parses to 140,433 rows.
- Catalog: 7,789 course-supplied titles; exact upstream version was not conclusively documented, so it is used only for descriptive counts and is not redistributed.

Raw files are excluded. Code is MIT-licensed; the data keep their source licences. The churn and review tables have no shared user key and remain separate. Review content can contain public usernames in the raw file. Only ten short disagreement excerpts are exported: usernames/IDs are excluded, contact-like tokens are redacted, and excerpts remain under the review source licence.
