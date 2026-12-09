# Who Owns Who?
FastAPI app serving the Phase 10 smartphone addiction model (top 10 inputs; the other 8 are left blank).

## Run locally
    pip install -r requirements-dev.txt
    pytest
    uvicorn main:app --reload      # http://127.0.0.1:8000

## Deploy (once)
1. Create an empty GitHub repository, then in this folder:
       git init -b main
       git add .
       git commit -m "Initial app"
       git remote add origin https://github.com/YOUR_NAME/who-owns-who.git
       git push -u origin main
2. On Render: New > Blueprint > choose the repository > apply.

## CI/CD demo for faculty
1. Show the live page and the version and commit at the bottom.
2. Change VERSION in main.py to "1.1.0", commit and push.
3. GitHub > Actions: tests run. Render deploys only after they pass.
4. Refresh the page: new version and commit.
5. Break it on purpose: in tests/test_app.py change `is True` to `is False`, push.
   The check fails and Render keeps the old version. Then undo with `git revert HEAD` and push.
