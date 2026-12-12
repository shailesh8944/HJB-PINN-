'Place this script in the same folder as the four STEP files, then double-click it
'on a Windows computer with SOLIDWORKS installed. It writes the native part
'files into a new SolidWorks_Parts folder and never overwrites an existing file.
Option Explicit

Dim fso, sourceFolder, outputFolder, names, swApp, report, i
Dim sourcePath, outputPath, importData, part, importErrors
Dim saveErrors, saveWarnings, saveOK, message

Set fso = CreateObject("Scripting.FileSystemObject")
sourceFolder = fso.GetParentFolderName(WScript.ScriptFullName)
outputFolder = fso.BuildPath(sourceFolder, "SolidWorks_Parts")

If Not fso.FolderExists(outputFolder) Then fso.CreateFolder outputFolder
Set report = fso.CreateTextFile(fso.BuildPath(outputFolder, "conversion_log.txt"), True)

On Error Resume Next
Set swApp = GetObject(, "SldWorks.Application")
If swApp Is Nothing Then
    Err.Clear
    Set swApp = CreateObject("SldWorks.Application")
End If
If Err.Number <> 0 Or swApp Is Nothing Then
    message = "SOLIDWORKS could not be started. Run this on a Windows computer with SOLIDWORKS installed."
    report.WriteLine message
    report.Close
    MsgBox message, vbCritical, "STEP conversion"
    WScript.Quit 1
End If
Err.Clear
swApp.Visible = True

names = Array( _
    "01_Bottom_Hemisphere_120", _
    "02_Top_Hemisphere_120_noport", _
    "03_Main_Deck_C3", _
    "04_Battery_Cradle_600mAh" _
)

For i = 0 To UBound(names)
    sourcePath = fso.BuildPath(sourceFolder, names(i) & ".step")
    outputPath = fso.BuildPath(outputFolder, names(i) & ".SLDPRT")

    If Not fso.FileExists(sourcePath) Then
        report.WriteLine "MISSING: " & sourcePath
    ElseIf fso.FileExists(outputPath) Then
        report.WriteLine "SKIPPED (already exists): " & outputPath
    Else
        Err.Clear
        Set importData = swApp.GetImportFileData(sourcePath)
        importErrors = 0
        Set part = swApp.LoadFile4(sourcePath, "r", importData, importErrors)
        If Err.Number <> 0 Or part Is Nothing Then
            report.WriteLine "IMPORT FAILED: " & names(i) & " | API error " & Err.Number & " | import code " & importErrors
            Err.Clear
        Else
            saveErrors = 0
            saveWarnings = 0
            Err.Clear
            saveOK = part.Extension.SaveAs(outputPath, 0, 1, Nothing, saveErrors, saveWarnings)
            If Err.Number <> 0 Or Not saveOK Then
                report.WriteLine "SAVE FAILED: " & names(i) & " | API error " & Err.Number & " | save code " & saveErrors
                Err.Clear
            Else
                report.WriteLine "SAVED: " & outputPath & " | warning code " & saveWarnings
            End If
            swApp.CloseDoc part.GetTitle
        End If
        Set part = Nothing
        Set importData = Nothing
    End If
Next

report.Close
MsgBox "Finished. Check SolidWorks_Parts\conversion_log.txt for the result.", vbInformation, "STEP conversion"
