"""make_demo_db.py —— 造一个能真查的教学数据库

跑法：
    .\\.venv\\Scripts\\python.exe make_demo_db.py

产出：data/demo.db（三张表：students / courses / scores）

为什么不用你自己的真实数据：先把链路跑通。等它稳了，再换成课表、成绩单、
或者你导出的任何 CSV —— 只要建表和这里一样，工具代码一行都不用改。
"""

import os
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "demo.db")

STUDENTS = [
    # id, name, major, grade, city
    (1, "胡琛培", "软件工程", "2024", "广州"),
    (2, "李思远", "软件工程", "2024", "佛山"),
    (3, "王雨桐", "计算机科学与技术", "2024", "深圳"),
    (4, "陈子豪", "人工智能", "2023", "广州"),
    (5, "张梦琪", "软件工程", "2025", "东莞"),
    (6, "刘一帆", "计算机科学与技术", "2025", "珠海"),
    (7, "赵晓雯", "人工智能", "2024", "广州"),
    (8, "周正阳", "软件工程", "2023", "中山"),
]

COURSES = [
    # id, name, teacher, credit
    (1, "数据结构", "林建国", 4.0),
    (2, "操作系统", "苏敏", 3.5),
    (3, "计算机网络", "郑海涛", 3.0),
    (4, "数据库原理", "何静", 3.5),
    (5, "机器学习", "徐立", 3.0),
    (6, "软件工程导论", "林建国", 2.0),
]

SCORES = [
    # student_id, course_id, score, term
    (1, 1, 92, "2024-秋"), (1, 2, 85, "2025-春"), (1, 3, 78, "2025-春"),
    (1, 4, 88, "2025-秋"), (1, 5, 90, "2025-秋"), (1, 6, 95, "2024-秋"),
    (2, 1, 76, "2024-秋"), (2, 2, 68, "2025-春"), (2, 3, 72, "2025-春"),
    (2, 4, 81, "2025-秋"), (2, 6, 84, "2024-秋"),
    (3, 1, 88, "2024-秋"), (3, 2, 91, "2025-春"), (3, 3, 86, "2025-春"),
    (3, 4, 93, "2025-秋"), (3, 5, 79, "2025-秋"),
    (4, 1, 65, "2023-秋"), (4, 2, 58, "2024-春"), (4, 3, 71, "2024-春"),
    (4, 4, 62, "2024-秋"), (4, 5, 55, "2024-秋"),
    (5, 1, 83, "2025-秋"), (5, 6, 90, "2025-秋"),
    (6, 1, 79, "2025-秋"), (6, 3, 84, "2025-秋"),
    (7, 1, 94, "2024-秋"), (7, 4, 89, "2025-秋"), (7, 5, 96, "2025-秋"),
    (8, 2, 73, "2023-春"), (8, 4, 77, "2024-秋"), (8, 6, 86, "2023-秋"),
]


def main():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"已删除旧的 {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(
            """
            CREATE TABLE students (
                id    INTEGER PRIMARY KEY,
                name  TEXT NOT NULL,
                major TEXT NOT NULL,
                grade TEXT NOT NULL,
                city  TEXT
            );
            CREATE TABLE courses (
                id      INTEGER PRIMARY KEY,
                name    TEXT NOT NULL,
                teacher TEXT NOT NULL,
                credit  REAL NOT NULL
            );
            CREATE TABLE scores (
                student_id INTEGER NOT NULL REFERENCES students(id),
                course_id  INTEGER NOT NULL REFERENCES courses(id),
                score      REAL NOT NULL,
                term       TEXT NOT NULL,
                PRIMARY KEY (student_id, course_id)
            );
            """
        )
        conn.executemany("INSERT INTO students VALUES (?,?,?,?,?)", STUDENTS)
        conn.executemany("INSERT INTO courses VALUES (?,?,?,?)", COURSES)
        conn.executemany("INSERT INTO scores VALUES (?,?,?,?)", SCORES)
        conn.commit()

        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("students", "courses", "scores")
        }
    finally:
        conn.close()

    print(f"已生成 {DB_PATH}")
    print(f"  students={counts['students']}  courses={counts['courses']}  scores={counts['scores']}")
    print("\n试一条查询（平均分最高的学生）：")
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    for row in conn.execute(
        """
        SELECT s.name, s.major, ROUND(AVG(sc.score), 1) AS avg_score, COUNT(*) AS n
        FROM students s JOIN scores sc ON sc.student_id = s.id
        GROUP BY s.id ORDER BY avg_score DESC LIMIT 3
        """
    ):
        print("   ", row)
    conn.close()


if __name__ == "__main__":
    main()
