# Security Policy

## Supported Versions

We release patches for security vulnerabilities. Which versions are eligible for receiving such patches depends on the CVSS v3.0 Rating:

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

Please report (suspected) security vulnerabilities to **[security@yourproject.com]**. You will receive a response from us within 48 hours. If the issue is confirmed, we will release a patch as soon as possible depending on complexity.

## Security Best Practices

When using this project:

1. **Never commit sensitive data** (API keys, credentials) to the repository
2. **Use environment variables** for configuration
3. **Keep dependencies updated** regularly
4. **Review the .gitignore** file to ensure sensitive files are excluded
5. **Use HTTPS** for production deployments
6. **Validate user inputs** before processing
7. **Sanitize data** before displaying to users

## Known Security Considerations

- Model files (.pkl) can execute arbitrary code when loaded. Only load models from trusted sources.
- Webcam access requires user permission. Always inform users when accessing camera.
- API endpoints should be protected with rate limiting in production.
