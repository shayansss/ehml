C====================================================================
C
C     Model prestressed cartilage and osmotic pressure in Abaqus.
C     Use fea_core.py to initialize material state at each point.
C
C====================================================================
C
C     Initialize spatially varying material parameters in SDVINI.
C
C     Input:
C     STATEV  - State variables.
C     COORDS  - Coordinate information.
C     NSTATV  - Number of state variables.
C     NCRDS   - Number of coordinates.
C     NOEL    - Element number.
C     NPT     - Integration point number.
C     LAYER, KSPT - Unused.
C
C     Output:
C     Updated state variables (STATEV).
C
C     STATEV arguments:
C     1       --->  GAG constant
C     2       --->  Current collagen fraction
C     3       --->  Current solid fraction
C     4       --->  1 for inverse FEA, 0 for others
C     5       --->  GAG pressure
C     13      --->  Reference solid fraction
C     14      --->  Reference collagen fraction
C     15      --->  DET(F)
C     16 - 42 --->  Updated fibril directions
C     43 - 69 --->  Reference fibril directions after prestressing
C     70 - 75 --->  Fibrillar stress components
C     76 - 81 --->  Non-fibrillar stress components
C     82 - 90 --->  Initial DFGRD1
C     91 - 93 --->  Initial coordinates
C     94 - 96 --->  Updated coordinates
C
      SUBROUTINE SDVINI(STATEV,COORDS,NSTATV,NCRDS,NOEL,NPT,
     1 LAYER,KSPT)
C
      INCLUDE 'ABA_PARAM.INC'
C
      DIMENSION STATEV(NSTATV),COORDS(NCRDS)

      DOUBLE PRECISION intPoint
      INTEGER i, k0, k1, k2, LenFil
      CHARACTER FilLoc*42, NoelTxt*10
      PARAMETER (ZERO=0.D0,ONE=1.D0)
C
      FilLoc = 'C:\temp\DA\txt\DATA.txt'
      LenFil = LEN_TRIM(FILLOC)
C
      OPEN(UNIT=29,FILE=FilLoc(:LenFil),STATUS='OLD')
       READ(29,*,end=10) k0
10    CLOSE(UNIT=29)
C
      IF (k0.EQ.0) THEN
C
       DO i = 1,NSTATV
        STATEV(i) = 0.01  ! Avoid zero material parameters.
       ENDDO
C
       STATEV(1) = ZERO
C
       DO i = 1,NCRDS
        STATEV(90+i) = COORDS(i)
        STATEV(93+i) = COORDS(i)
       ENDDO
C
      ELSEIF (ABS(k0).EQ.1) THEN
C
       DO i = 1,NSTATV
        STATEV(i) = ZERO
       ENDDO
C
C     Replace DATA.txt with the element-specific filename.
C
       LenFil = LenFil - 8
       WRITE(NoelTxt, '(I8)') NOEL
       k1 = 0
       k2 = 0
       DO i = 1, LEN(NoelTxt)
        IF (NoelTxt(i:i).NE.' ') THEN
         IF (k1.EQ.0) THEN
           k1 = i
         ENDIF
         k2 = i
         LenFil = LenFil + 1
        ENDIF
       ENDDO
       i = LenFil-LEN(NoelTxt(k1:k2))
       FilLoc = FilLoc(:i) // NoelTxt(k1:k2) // '.txt'
C
C     Read the row for this integration point.
C
       OPEN(UNIT=28,FILE=FilLoc(:LenFil+4),STATUS='OLD')
        DO WHILE (ABS(k0).EQ.1)
         READ(28,*,end=11) intPoint, STATEV(1), STATEV(2), STATEV(3),
     1    STATEV(16), STATEV(17), STATEV(18), STATEV(19), STATEV(20),
     2    STATEV(21), STATEV(22), STATEV(23), STATEV(24), STATEV(25),
     3    STATEV(26), STATEV(27), STATEV(28), STATEV(29), STATEV(30),
     4    STATEV(31), STATEV(32), STATEV(33), STATEV(34), STATEV(35),
     5    STATEV(36), STATEV(37), STATEV(38), STATEV(39), STATEV(40),
     6    STATEV(41), STATEV(42)
         IF (int(intPoint) .EQ. NPT) THEN
          GO TO 11
         ENDIF
        ENDDO
11     CLOSE(UNIT=28)
C
C     Distinguish inverse and forward analyses.
C
       IF (k0.EQ.-1) THEN
        STATEV(4) = ONE
       ELSE
        STATEV(4) = ZERO
        STATEV(5)=STATEV(1)
       ENDIF
       STATEV(15)=ONE
       DO i = 16,42
        STATEV(27+i) = STATEV(i)
       ENDDO
       STATEV(82) = ONE
       STATEV(85) = ONE
       STATEV(88) = ONE
      ENDIF
C
C     Retain solid and collagen fractions at the start of analysis.
      STATEV(13)=STATEV(3)
      STATEV(14)=STATEV(2)
C
      RETURN
      END
C
C====================================================================
C
C     Compute effective solid stress and material tangent in UMAT.
C
C     Input:
C     STRESS - Cauchy stress.
C     STATEV - State variables.
C     DDSDDE - Jacobian matrix
C     PROPS   - User-specified material constants in Abaqus CAE.
C     DFGRD0  - Deformation gradient tensor before deformation.
C     DFGRD1  - Deformation gradient tensor after deformation.
C     SSE, SPD, SCD, and the others - Unused.
C
C     Output:
C     Updated STRESS and DDSDDE
C
      SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,JSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),DFGRD1(3,3),
     4 JSTEP(4)
C
      DOUBLE PRECISION TRANF(3,3),DET,IDENT(3,3),INDEX(2,6),ALPHA1,
     1 ALPHA2,NVEC0(27),RH,W1,W2,W5,W6,
     2 EPS,FV1(3),HH,NEWV1(3),NSTR(NTENS),STR,LANDA,DELTAV(NTENS),
     3 BVEC(NTENS),C,NS0,E1MP,E2MP,DFGRD(3,3),EP,STRS(NTENS),
     4 STATE(NSTATV),GAG,VV(NTENS),DETC

      INTEGER i,j,m,n,K1,K2,K3,K4,K5,K6,KKK
      PARAMETER (ZERO=0.D0,ONE=1.D0,TWO=2.D0,THREE=3.D0,FOUR=4.D0,
     1 SEVEN=7.D0,SIX=6.D0)
C
C     Initialize identity tensors and stress components.
C
      DO i = 1, 3
       DELTAV(i)=ONE
       DO j = 1, 3
        IDENT(j,i) = ZERO
        TRANF(j,i) = ZERO
       ENDDO
       IDENT(i,i) = ONE
      ENDDO
      DO i = 1,NTENS
       STRESS(i)=ZERO
       STRS(i)=ZERO
       DO j = 1,NTENS
        DDSDDE(j,i)=ZERO
       ENDDO
      ENDDO
C
      IF (STATEV(4).EQ.ONE) THEN
        ALPHA1 = ZERO ! Disable osmotic stress for inverse analysis.
      ELSE
        ALPHA1=STATEV(1)
      ENDIF
C
      C = 3.009D0
      RH = STATEV(14)
      NS0 = STATEV(13)
C
      DO i = 4, NTENS
        DELTAV(i) = ZERO
      ENDDO
C
C     Map Voigt indices to symmetric tensor components.
      INDEX(1,1)=1
      INDEX(2,1)=1
      INDEX(1,2)=2
      INDEX(2,2)=2
      INDEX(1,3)=3
      INDEX(2,3)=3
      INDEX(1,4)=1
      INDEX(2,4)=2
      INDEX(1,5)=1
      INDEX(2,5)=3
      INDEX(1,6)=2
      INDEX(2,6)=3
C
      DO i = 1,27
       NVEC0(i) = STATEV(42+i)
      ENDDO
C
C     Perturb the deformation gradient for each tangent column.
C
      KKK=1
      EP=10D-8
      DO i = 1,3
       DO j = 1,3
        DFGRD(j,i)=DFGRD1(j,i)
       ENDDO
      ENDDO
      DO K6=1,NSTATV
       STATE(K6)=STATEV(K6)
      ENDDO
      i=1
      j=1
80    CONTINUE
      DO K1=1,3
       DO K2=1,3
        DFGRD1(K2,K1)=DFGRD(K2,K1)+(IDENT(K2,i)*DFGRD(j,K1)+IDENT(K2,j)
     1   *DFGRD(i,K1))*EP/TWO
       ENDDO
      ENDDO
90    CONTINUE
      DO K6=1,NTENS
       STRESS(K6)=ZERO
      ENDDO
      DO K6=1,NSTATV
       STATEV(K6)=STATE(K6)
      ENDDO
C
C     Compute volume change and left Cauchy-Green tensor.
C
      CALL TRANSPOSE(DFGRD1,TRANF)
      CALL VMATMUL(DFGRD1,TRANF,NTENS,BVEC)
      CALL DETERMINANT(DFGRD1,DET)
      HH=NS0*(RH*C)/(TWO*C+SEVEN)
      E1MP=PROPS(1)*HH
      E2MP=PROPS(2)*HH
C     Reduce density by C after the two primary fibrils.
      DO i=0,8
       IF (i.EQ.2) THEN
        E1MP=E1MP/C
        E2MP=E2MP/C
       ENDIF
       DO m = 1,3
        FV1(m)=ZERO
        DO n = 1,3
         FV1(m)=DFGRD1(m,n)*NVEC0(3*i+n)+FV1(m)
        ENDDO
       ENDDO
       LANDA=SQRT(FV1(1)**TWO+FV1(2)**TWO+FV1(3)**TWO)
       EPS=LOG(LANDA)
       DO n=1,3
        NEWV1(n)=FV1(n)/LANDA
        STATEV(n+3*i+15)=NEWV1(n)
       ENDDO
       IF (EPS.GT.ZERO) THEN
        STR=(E1MP+E2MP*EPS)*EPS*LANDA/DET
        DO K6=1,NTENS
         K3=INDEX(1,K6)
         K4=INDEX(2,K6)
         VV(K6)=NEWV1(K3)*NEWV1(K4)
         STRS(K6)=STR*VV(K6)
         STRESS(K6)=STRESS(K6)+STRS(K6)
        ENDDO
       ENDIF
      ENDDO
      DO K1=1,NTENS
        STATEV(69+K1)=STRESS(K1)
      ENDDO
C
C     Compute non-fibrillar stress.
      GM=0.723D0
      GM=GM*NS0*(ONE-RH)
      W5=GM/DET
      W6=((LOG(DET)/SIX)*(((THREE*NS0/(DET-NS0))
     1 *((DET*LOG(DET)/(DET-NS0))-TWO))-FOUR)+(DET**(TWO/THREE)))*W5
      DO K6=1,NTENS
       NSTR(K6)=-DELTAV(K6)*W6+BVEC(K6)*W5
      ENDDO
      DO K1=1,NTENS
        STATEV(75+K1)=NSTR(K1)
      ENDDO
C
      IF (PROPS(3).EQ.1) THEN
       IF (JSTEP(1).EQ.1) THEN
        STATEV(15)=DET ! Save equilibrium volume ratio.
        ALPHA2=ZERO
        DETC=ONE
       ELSE
        DETC=DET/STATEV(15)
        ALPHA2=PROPS(4)
       ENDIF
       GAG=ALPHA1*(DETC**(-ALPHA2))
      ELSE
       ALPHA2=PROPS(4)
       GAG=ALPHA1*(DET**(-ALPHA2))-ALPHA1
      ENDIF
C
      STATEV(5)=GAG
      DO K6=1,3
       STRESS(K6)=NSTR(K6)-GAG+STRESS(K6)
      ENDDO
      DO K6=4,NTENS
       STRESS(K6)=NSTR(K6)+STRESS(K6)
      ENDDO
C
C     Restore the unperturbed response after all tangent columns.
C
      IF (KKK.LT.NTENS) THEN
       DO K5=1,NTENS
        DDSDDE(K5,KKK)=STRESS(K5)*DET
       ENDDO
       KKK=KKK+1
       i=INDEX(1,KKK)
       j=INDEX(2,KKK)
       GO TO 80
      ENDIF
      IF (KKK.EQ.NTENS) THEN
       DO K5=1,NTENS
        DDSDDE(K5,KKK)=STRESS(K5)*DET
       ENDDO
       DO K1=1,3
        DO K2=1,3
         DFGRD1(K2,K1)=DFGRD(K2,K1)
        ENDDO
       ENDDO
       KKK=KKK+1
       GO TO 90
      ENDIF
      W2=ONE/EP
      W1=W2/DET
      DO K6=1,NTENS
       DO K5=1,NTENS
        DDSDDE(K5,K6)=W1*DDSDDE(K5,K6)-W2*STRESS(K5)
       ENDDO
      ENDDO
C
C     Update current collagen and solid fractions.
C
      STATEV(2)=RH/DET
      STATEV(3)=NS0/DET
C
      RETURN
      END
C
C====================================================================
C
C     Transpose a 3x3 matrix.
C
C     Input:
C     A - 3D matrix to be transposed
C
C     Output:
C     AT - Transposed matrix
C
      SUBROUTINE TRANSPOSE(A,AT)
      INTEGER i, j
      DOUBLE PRECISION A(3,3), AT(3,3)
      DO i = 1, 3
       DO j = 1, 3
        AT(j,i) = A(i,j)
       ENDDO
      ENDDO
      RETURN
      END
C
C====================================================================
C
C     Compute the determinant of a 3x3 matrix.
C
C     Input:
C     A - 3D matrix
C
C     Output:
C     DET - Determinant of matrix A
C
      SUBROUTINE DETERMINANT(A,DET)
      DOUBLE PRECISION A(3,3), DET
      DET=A(1,1)*A(2,2)*A(3,3)-A(1,1)*A(2,3)*A(3,2)
     1 -A(2,1)*A(1,2)*A(3,3)+A(2,1)*A(1,3)*A(3,2)
     2 +A(3,1)*A(1,2)*A(2,3)-A(3,1)*A(1,3)*A(2,2)
      RETURN
      END
C
C====================================================================
C
C     Store a symmetric matrix product in Voigt notation.
C
C     Input:
C     A - First 2D or 3D matrix
C     B - Second 2D or 3D matrix
C     N - Number of components (4 in 2D, 6 in 3D).
C
C     Output:
C     C - Resulting product in Voigt notation
C
      SUBROUTINE VMATMUL(A,B,N,C)
      DOUBLE PRECISION A(3,3), B(3,3), C(N)
      C(1)=A(1,1)*B(1,1)+A(1,2)*B(2,1)+A(1,3)*B(3,1)
      C(2)=A(2,1)*B(1,2)+A(2,2)*B(2,2)+A(2,3)*B(3,2)
      C(3)=A(3,1)*B(1,3)+A(3,2)*B(2,3)+A(3,3)*B(3,3)
      C(4)=A(1,1)*B(1,2)+A(1,2)*B(2,2)+A(1,3)*B(3,2)
      IF (N.EQ.6) THEN
        C(5)=A(1,1)*B(1,3)+A(1,2)*B(2,3)+A(1,3)*B(3,3)
        C(6)=A(2,1)*B(1,3)+A(2,2)*B(2,3)+A(2,3)*B(3,3)
      ENDIF
      RETURN
      END
C
