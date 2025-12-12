#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QLabel>
#include <QGroupBox>
#include <QPushButton>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QTextEdit>
#include <QList>
#include <QMouseEvent>
#include <QDialog>
#include <QScrollArea>
#include <QGridLayout>
#include <QCheckBox>
#include <QRadioButton>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QFrame>


#include "services/processing_service.hpp"

// ===============================================
//    LABEL CLICKABLE (para abrir imagen grande)
// ===============================================

class ClickableLabel : public QLabel {
    Q_OBJECT
public:
    explicit ClickableLabel(QWidget *parent = nullptr) : QLabel(parent) {}

signals:
    void clicked();

protected:
    void mousePressEvent(QMouseEvent *event) override {
        QLabel::mousePressEvent(event);
        emit clicked();
    }
};

// ===============================================
//                MAINWINDOW
// ===============================================

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    // ========== BOTONES ==========
    void onLoadClicked();
    void onProcessClicked();
    void onStatsClicked();

private:
    // ===============================================
    //   BACKEND
    // ===============================================
    ProcessingService service;
    QString currentPath;

    // ===============================================
    //   ENUM PARA MÉTODOS DE SUAVIZADO
    // ===============================================
    enum class SmoothingMethod {
        Gaussian,
        LoG
    };

    SmoothingMethod smoothingMethod;

    // ===============================================
    //   WIDGETS PRINCIPALES
    // ===============================================
    QLabel *title;
    QLabel *infoLabel;    // Mensaje informativo arriba del pipeline
    QTextEdit *logBox;
    QWidget *leftPanel;
    QWidget *rightPanel;
    QWidget *pipelinePanel;
    QScrollArea *pipelineScroll;
    QGridLayout *pipelineGrid;

    // ===============================================
    //   BOTONES Y OPCIONES (PANEL IZQUIERDO)
    // ===============================================
    QPushButton *btnLoad;
    QPushButton *btnProcess;
    QPushButton *btnStats;
    QCheckBox *chkDncnn;
    QGroupBox *smoothingGroup;
    QRadioButton *rbLoG;
    QFrame* separator();

    // === Parámetros de Gaussian ===
    QGroupBox *gaussianParams;
    QSpinBox    *spinGaussKernel;
    QDoubleSpinBox *spinGaussSigma;
    QFormLayout *gaussLayout;

    // === Parámetros de CLAHE ===
    QGroupBox *claheParams;
    QDoubleSpinBox *spinCLAHEClip;
    QSpinBox       *spinCLAHEGrid;
    QFormLayout *claheLayout;

    QGroupBox *morphGroup;
    QCheckBox *chkOpen;
    QCheckBox *chkClose;
    QCheckBox *chkContrastStretch;
    QCheckBox *chkCLAHE;
    QCheckBox *chkErode;
    QCheckBox *chkDilate;
    QList<QPushButton*> allButtons;

    // === Parámetros Sobel ===
    QGroupBox   *sobelParams;
    QSpinBox    *spinSobelKernel;
    QDoubleSpinBox *spinSobelScale;

    // === Parámetros Canny ===
    QGroupBox   *cannyParams;
    QDoubleSpinBox *spinCannyLow;
    QDoubleSpinBox *spinCannyHigh;
    QSpinBox    *spinCannyGaussK;
    QDoubleSpinBox *spinCannyGaussSigma;
    QSpinBox    *spinCannyBilDiameter;
    QDoubleSpinBox *spinCannyBilSigmaColor;
    QDoubleSpinBox *spinCannyBilSigmaSpace;

    // === Parámetros Threshold ===
    QGroupBox *thresholdParams;
    QSpinBox *spinThresholdValue;

    // ===============================================
    //   LAYOUTS
    // ===============================================
    QVBoxLayout *leftLayout;
    QVBoxLayout *rightLayout;
    QHBoxLayout *middleLayout;
    QVBoxLayout *mainLayout;

    // ===============================================
    //   HELPER FUNCTIONS (UI + LÓGICA)
    // ===============================================
    void logInfo(const QString &msg);
    void logError(const QString &msg);
    void flashButton(QPushButton *btn);
    void showLargeROI(const cv::Mat &img, const QString &title);

    // Pipeline visual
    void clearPipelineGrid();
    void addPipelineCell(const cv::Mat &img, const QString &title, int row, int col);
    void runPipeline();

    // ===============================================
    //   CREACIÓN DE COMPONENTES
    // ===============================================
    void createHeader();
    void createButtons();
    void createLogPanel();
    void createPipelinePanel();

    // ===============================================
    //   ARMADO DE LAYOUTS
    // ===============================================
    void assembleLeftPanel();
    void assembleRightPanel();
    void assembleMainLayout();

    // ===============================================
    //   ESTILOS
    // ===============================================
    void applyButtonStyles();
    void applyGlobalStyles();

    // ===============================================
    //   CONEXIONES
    // ===============================================
    void connectButtons();
    void connectSmoothingOptions();
};

#endif // MAINWINDOW_H
