# GitHub Setup Guide

처음 GitHub에 올릴 때 한 번만 따라 하면 됩니다.

## 1. 현재 폴더에서 Git 상태 확인

```powershell
git status
```

만약 `dubious ownership` 메시지가 나오면 아래 명령을 한 번 실행합니다.

```powershell
git config --global --add safe.directory "C:/Users/user/Documents/New project"
```

## 2. 첫 커밋 만들기

```powershell
git add .
git commit -m "chore: initialize ai4i anomaly detection project"
```

처음 커밋할 때 이름/이메일 설정이 필요하다고 나오면 아래처럼 설정합니다.

```powershell
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

## 3. GitHub에서 새 repository 만들기

GitHub에서 새 repository를 만들고, 이름은 예를 들어 아래처럼 정합니다.

```text
ai4i-anomaly-detection
```

## 4. 로컬 저장소와 GitHub 연결

GitHub가 보여주는 repository URL을 사용합니다.

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_ID/ai4i-anomaly-detection.git
git push -u origin main
```

## 5. Colab에서 notebook 열기

GitHub에 올라간 `.ipynb` 파일을 열고, URL을 아래 형식으로 바꿔서 Colab에서 사용할 수 있습니다.

```text
https://colab.research.google.com/github/YOUR_ID/ai4i-anomaly-detection/blob/main/notebooks/00_eda.ipynb
```

팀원별 링크는 `docs/colab_links.md`에 정리합니다.

