
pipeline {
    agent any

    options {
        skipDefaultCheckout()
        disableConcurrentBuilds()
        timestamps()
    }

    stages {

        stage('Checkout') {
            steps {
                echo 'Retrieving IntelliRetouch source code'

                deleteDir()
                checkout scm

                sh 'git log -1 --oneline'
            }
        }

        stage('Build') {
            steps {
                echo 'Preparing Python backend'

                sh '''
                    python3 -m venv .venv

                    .venv/bin/python -m pip install \
                        -r backend/requirements.txt

                    .venv/bin/python -m pip install \
                        pytest httpx

                    .venv/bin/python -m compileall \
                        -q backend/app
                '''

                echo 'Building React frontend'

                dir('frontend') {
                    sh 'npm ci'
                    sh 'npm run build'
                }
            }
        }

        stage('Test') {
            steps {
                echo 'Running backend tests'

                sh '''
                    mkdir -p test-reports

                    .venv/bin/python -m pytest \
                        backend/tests -v \
                        --junitxml=test-reports/backend.xml
                '''

                echo 'Checking frontend code'

                dir('frontend') {
                    sh 'npm run lint'
                }
            }
        }
    }


    post {
        always {
            junit testResults: 'test-reports/*.xml',
                allowEmptyResults: true
        }

        success {
            echo 'Generating IntelliRetouch artifact'

            sh '''
                mkdir -p artifacts

                git rev-parse HEAD > VERSION.txt

                tar --exclude='__pycache__' \
                    --exclude='*.pyc' \
                    -czf artifacts/intelliretouch-${BUILD_NUMBER}.tar.gz \
                    backend/app \
                    backend/requirements.txt \
                    frontend/dist \
                    VERSION.txt

                ls -lh artifacts/
            '''

            archiveArtifacts artifacts: 'artifacts/*.tar.gz',
                            fingerprint: true

            echo 'IntelliRetouch CI pipeline succeeded'
        }

        failure {
            echo 'Pipeline failed. Check Console Output.'
        }
    }

}
