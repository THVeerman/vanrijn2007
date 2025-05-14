       PROGRAM TR2004
C
C
      dimension zz(200),uca(200),ucwa(200),caf(200),
     *          cat(200),ssca(200),sswa(200)
c
      character line*80
      common/niorez/tp,vr,phi,g,pi,hd
      dimension dsi(100),psi(100),wsi(100),dsteri(100),
     *          dshi(100),egfi(100),taucri(100),tacr1i(100),
     *          cai(100),tcwi(100),betai(100),FC1i(100),FW1i(100)
      external fwl,tolx
      logical log
c
       call disp
C
C  READING INPUT FROM SCREEN AND WRITING TO TRANSPOR.OUT
C
      call lees(hd,vr,ur,hs,tp,phi,ns,dsi,psi,d10,d50,d90,
     *          pclay,type,fcr,te,sa)
c
c   if ns (fractions ) > 1 calculate d10,d50,d90 etc
c   fraction 0 to 8 micron is clay (Pclay)
c   fraction 8 to 32 micron is fine silt
c   fraction 32 to 62 micron is coarse silt;
c   fraction 62 to 125 micron is fine sand;
c   fraction 125 to 500 micron is medium sand
c   fraction 500 to 2000 micron is coarse sand
c
c
c     fch1= cohesive sediment factor for sediments smaller 
c           than about 62 microns
c     pclay can be estimated 
c     with Pclay=1.-((d50-dclay)/(dsand-dclay))**0.1
c
      dclay=0.000008
      dsilt=0.000032
      dsand=0.000062
      dgravel=0.002
c
c
c     sediments smaller than 0.5dsilt=16 um can be assumed 
c     to be transported as flocs/aggregates??
c
      
c      
      if(abs(vr).lt.0.0001)vr=0.001
c      
      if(ns.gt.1)then
        call calc(dsi,psi,d10,d50,d90,dm,egfi,pclay,ns)
      else
        psi(1)=1.
        dsi(1)=d50
        dm=d50
        egfi(1)=1.
      endif
c
      fch2=d50/(1.5*dsand)
      if(fch2.ge.1.)fch2=1.
      if(fch2.lt.0.3)fch2=0.3
      Fsilt=dsand/d50
      if(Fsilt.le.1.)Fsilt=1.
C
C
C  INITIALIZING PARAMETERS
C
      call init(hd,hs,ub,tp,phi,nn,tanif,g,pi,cl,rhow,rhos,rnu,
     *          del,dsh,d50h,wsi,wsb,rkap,dster,dsterm,
     *          dsteri,d50,dsi,dm,ns,te,dshi,sa,tanbx,tanby)
C
C   WAVE PARAMETERS
C
      IF(HD.LE.0.)STOP 'WATER DEPTH .LE. 0'
      IF (TP.GE.1.) THEN
         xx=.1
         yy= 2.*tp*tp
         uugg=VR
         VR=0.
         call zeroin(xx,yy,log,fwl,tolx)
             if(.not.log)then
                stop 'zeroin no wave length'
             else
                yy=4.0*xx
                xx=.2*xx
                VR=uugg
                call zeroin(xx,yy,log,fwl,tolx)
                  if(.not.log)then
                    stop 'zeroin no wave length'
                  else
                    rls=xx
                  endif
             endif
C
         arg=2.*pi*hd/rls
         tp1=tp/(1.-(VR*tp*cos(phi))/rls)
             IF (ARG.GT.50.) THEN
                ABW=0.
                FW=0.
                FW1=0.
                UBW=0.
             ELSE
                ABW=HS/(2.*SINH(ARG))
                FW=0.
                FW1=0.
                UBW  = 2.*PI/TP1*ABW
             ENDIF
       ELSE
C      If TP less then 1 s; TP is set to 1 s in subroutine INIT.
         ABW=0.
         RLS=0.
         FW=0.
         FW1=0.
         UBW=0.
         tp1=tp
       ENDIF
c
c   VELOCITY VECTOR DUE TO MAIN CURRENT AND WAVE-RELATED RETURN CURRENT
c
      htrough=hd*(0.95-0.35*(hs/hd))
      if(abs(ur-9.).lt.1.e-6)
     *ur=-0.125*g**0.5*hs**2/(hd**0.5*htrough)
c
c   ur is defined with respect to the wave dir.; ur is always negative;
c   which means against the wave dir.; if phi=180 (waves against current)
c   then ur cos(phi) will be pos.; thus ur in same direction as vr
c
      Vrr=(VR**2+ur**2+2.*vr*ur*cos(phi))**0.5
C
c   WAVE VELOCITY ASYMMETRY ACCORDING TO ISOBE-HORIKAWA
c    (modified by Grasmeijer April 2003)
c
       rr=-0.4*hs/hd+1.0 
       umax=rr*2.*ubw
       t1=tp1*(g/hd)**0.5
       u1=umax/(g*hd)**0.5
       a11=-0.0049*(t1)**2-0.069*(t1)+0.2911
       raIH=-5.25-6.1*tanh(a11*u1-1.76)
       if(raIH.le.0.5)raIH=0.5
       bs=((tanbx)**2+(tanby)**2)**0.5 
       rmax=-2.5*hd/rls+0.85
       if(rmax.ge.0.75)rmax=0.75
       if(rmax.le.0.62)rmax=0.62
       ubwfor=umax*(0.5+(rmax-0.5)*tanh((raIH-0.5)/(rmax-0.5)))
       ubwback=umax-ubwfor
c       ubwfor=
c       ubwback=
c
c       ubwfor=..... can be used if measured
c       ubwback=.....can be used if measured
c
C    REPRESENTATIVE PEAK ORBITAL VELOCITY FOR REFERENCE CONCENTRATION
c
      UBWr=(0.5*ubwfor**3.0+0.5*UBwback**3.0)**(1./3.)
C
c    BED ROUGHNESS HEIGHTS (RC and RW)
C
      Uhulp=UBWr+abs(ur)
      Uwc=((Uhulp)**2+(VR)**2)**0.5
      RMob=Uwc**2/(del*g*d50)
c     current-related roughness due to ripples
      RCr=0.
      fcoarse=(0.25*dgravel/d50)**1.5
      if(fcoarse.ge.1.)fcoarse=1.
      if(RMob.le.50.0)RCr=150*fcoarse*d50
      if(RMob.gt.50.0.and.RMob.le.250.0)
     *RCr=(-0.65*RMob+182.5)*fcoarse*d50
      if(RMob.gt.250.0)RCr=20.0*fcoarse*d50
c      RCr=fcoarse*((85.-65.*tanh(0.015*(RMob-150.)))*d50)
      if(d50.le.dsilt)RCr=20.0*dsilt
      if(RCr.le.d90)RCr=d90
      if(RCr.ge.0.1)RCr=0.1
C     current-related roughness due to megaripples in rivers, 
c     estuaries and coastal seas and represents the larger
c     scale bed roughness 
      RCmr=0.
      if(RMob.le.50.0)RCmr=0.0002*fch2*Rmob*hd
      if(RMob.gt.50.0.and.RMob.le.550.0)
     *RCmr=fch2*(-0.00002*RMob+0.011)*hd
      if(RMob.gt.550.0)RCmr=0.0
      if(RCmr.gt.0.2)RCmr=0.2
      if(RCmr.lt.0.02.and.d50.ge.1.5*dsand)RCmr=0.02
      if(RCmr.lt.0.02.and.d50.lt.1.5*dsand)
     *RCmr=200.*(d50/(1.5*dsand))*d50
      if(d50.lt.1.5*dsand)
     *RCmr=200.*(d50/(1.5*dsand))*d50 
      if(d50.le.dsilt)RCmr=0.
C     current-related roughness due to dunes in rivers
       RCd=0.
      if(TYPE-1.0.le.0.000001)then
      if(RMob.le.100.0.and.Hs.le.0.01)
     *RCd=0.0004*fch2*RMob*hd
      if(RMob.gt.100.0.and.RMob.le.600.0.
     *and.Hs.le.0.01)RCd=fch2*(-0.00008*RMob+0.048)*hd
      if(RMob.gt.600.0.and.Hs.le.0.01)RCd=0.02
      if(d50.lt.1.5*dsand)
     *RCd=200.*(d50/(1.5*dsand))*d50 
      if(d50.le.dsilt)Rcd=0.
      if(rcd.gt.1.0)RCd=1.
      endif
c
c     wave-related roughness due to ripples
       rwr=0.
       if(RMob.le.50.0)RWr=150*fcoarse*d50
       if(RMob.gt.50.0.and.RMob.le.250.0)
     *rwr=(-0.65*RMob+182.5)*fcoarse*d50
       if(RMob.gt.250.0)RWr=20.0*fcoarse*d50
c       rwr=fcoarse*((85.-65.*tanh(0.015*(RMob-150.)))*d50)
       if(d50.le.dsilt)RWr=20.0*dsilt
       if(RWr.ge.0.1)RWr=0.1
c     
       RC=(RCr**2+RCmr**2+RCd**2)**0.5
       RW=RWr
       if(RC.lt.0.001)RC=0.001
c
c
C    STREAMING AT EDGE OF WAVE BOUNDARY LAYER
C
       uspar=((UBWfor+UBWback)/2.)**2/(RLS/TP1)
       RRR=TP1*((UBWfor+UBWback)/2./(2.*pi))/RW
       if(RRR.le.1.)ustream=-1.0*uspar
       if(RRR.gt.1..and.RRR.le.100.)
     *ustream=(-1.+0.875*Alog10(RRR))*uspar
       if(RRR.gt.100.)ustream=0.75*uspar
       ub=ustream
c      
c
c     FACTOR FOR ASYMMETRY-RELATED SUSPENDED TRANSPORT
c
      asym=0.
      if(abw.gt.0.)asym=ubwfor/(ubwfor+ubwback)
      UBF3=(UBWFOR)**3.
      UBF4=(UBWFOR)**4.
      UBB3=(UBWBACK)**3.
      UBB4=(UBWBACK)**4.
      FAKTOR=0.
       Phasef=1.
      PP=RWr/(wsb*Tp1)
      PPCR=0.1
      Phasef=-tanh(100.*(PP-PPCR))
      IF(ABS(UBF3+UBB3).GT.0.0001)
     *FAKTOR=0.1*Phasef*(((UBF4-UBB4)/(UBF3+UBB3))+UB)
c
c    SUSPENDED SEDIMENT SIZE(DSUS), if ns=1
c     
c     
c      suspended size cannot be smaller than d50=16 um 
c      disintegration of bed flocs; minimum floc size=16 um
c
       Dsus=(1+0.0006*(d50/d10-1.0)*(RMob-550))*d50
       if(RMob.ge.550.0)Dsus=1.0*d50
       if(Dsus.le.0.5*(d10+d50))Dsus=0.5*(d10+d50)
       if(d50.le.dsilt)Dsus=D50
       if(dsus.le.0.5*dsilt)dsus=0.5*dsilt
c      lowest value is dsus=16 um
       dshh=0.01*g*del*Dsus**3./rnu/rnu
       if(Dsus.lt.1.5*dsand)wss=(del*g*Dsus*Dsus)/(18.*rnu)
       if(Dsus.ge.1.5*dsand.and.Dsus.lt.0.5*dgravel)
     * wss=(10.*rnu/Dsus)*((1.+dshh)**0.5-1.)
       if(Dsus.ge.0.5*dgravel)wss=1.1*(del*g*Dsus)**0.5
       if(ns.eq.1)wsi(1)=wss
c      
c         
C   WAVE-RELATED FRICTION FACTORS
C
      IF(ABW.GT.0.)FW=EXP(-6.+5.2*(ABW/RW)**(-0.19))
      IF(ABW.GT.0.)FW1=EXP(-6.+5.2*(ABW/D90)**(-0.19))
      IF(FW.GT.0.3 )FW=0.3
      IF(FW1.GT.0.05)FW1=0.05
C
C   CURRENT-RELATED FRICTION FACTORS
c
      CC=18.*ALOG10(12.*HD/RC)
      CC1=18.*ALOG10(12.*HD/D90)
      FC=0.24*ALOG10(12.*HD/RC)**(-2.0)
      FC1=0.24*ALOG10(12.*HD/D90)**(-2.0)
C
C   APPARENT ROUGHNESS      
c     
      GAMMA=0.
      h2=phi
      if(h2.gt.pi)h2=2.*pi-phi
      gamma=0.8+h2-0.3*h2*h2
      uratio=UBWr/vrr
      if(uratio.gt.5.)uratio=5.
      RA=EXP(GAMMA*uratio)*RC
      RCC=10.*RC
      IF(RA.GE.RCC)RA=RCC
      If(RA.GE.0.5*HD)RA=0.5*HD
      CCA=18.*ALOG(12.*HD/RA)
      FCA=0.24*ALOG10(12.*HD/RA)**(-2.0)
      TAUCA=0.125*RHOW*FCA*vrr*vrr
C
C     CRITICAL SHEAR STRESS ACCORDING TO SHIELDS AND KOMAR-MILLER
C
      call fdster(dster,taucr,taucr1,thetcr,pclay,g,d50,rhos,rhow,FCR)
      if(ns.eq.1)then
       taucrm=taucr
       taucri(1)=taucr
       tacr1i(1)=taucr1
       dsteri(1)=dster
      endif
      umcr=5.75*(del*g*d50)**0.5*(thetcr)**0.5*log10(4.*hd/d90)
      ubwcr=0.
      if(tp.gt.0.)then
       if(d50.le.0.0005)then
             ubwcr=(0.12*del*g*d50**0.5*tp**0.5)**0.667
       else
             ubwcr=(1.09*del*g*d50**0.75*tp**0.25)**0.57
       endif
      endif
      if(ns.gt.1)then
      call fdster(dsterm,taucrm,tacr1m,dum,pclay,g,dm,rhos,rhow,fcr)
c
      do 10 i=1,ns
       call fdster(dsteri(i),taucri(i),tacr1i(i),dum,pclay,g,dsi(i),
     *             rhos,rhow,fcr)
   10 continue
      endif
C
C  REFERENCE CONCENTRATION CA
C
      aa1=0.5*RCr
      aa2=0.5*RWr
      a=max(aa1,aa2)
      if(a.le.0.01)a=0.01
      if (a.le.rc/30.)a=rc/30.+max(aa1,aa2)
      UST=G**0.5*ABS(vrr)/CC
c
c   wave boundary layer and mixing layer thickness     
c
          DELm=0.
          DELw=0.
          IF(ABW.GT.0.)THEN
             DELW=0.36*ABW*(ABW/RW)**(-0.25)
             DELm=2.*DELw
          ENDIF
          DELm=max(DELm,rc)
          IF(DELm.le.Ra/29.9)DELm=ra/29.9
          If(DELm.ge.0.2)DELm=0.2
          If(DELM.le.0.05)DELm=0.05
c       
      h3=(ALOG(30.*DELM/RA)/ALOG(30.*DELM/RC))**2
      h4=((-1.+alog(30.*hd/rc))/(-1.+alog(30.*hd/ra)))**2 
      alfaw=h3*h4
      if(alfaw.lt.0.)alfaw=0.
      if(alfaw.gt.1.)alfaw=1.
      RMUC=FC1/FC
      if(rmuc.gt.1.)rmuc=1.
      RMUW=0.7/Dster
         if(Dster.ge.5.0)RMUW=0.14
         if(Dster.le.2.0)RMUW=0.35
      TAUC=0.125*RHOW*FC*vrr*vrr
      TAUW=0.25*RHOW*FW*UBWr*UBWr
      tauce=rmuc*tauc
      TAUCEF=RMUC*ALFAW*TAUC
      Tc=(tauce-taucr1)/taucr
      Tc=max(0.0001,Tc)
      TAUWEF=RMUW*TAUW
c      if(TAUWEF.le.0.25*RHOW*FW1*UBWR**2.)TAUWEF=0.25*RHOW*FW1*UBWR**2.
       TAUCWE=TAUCEF+TAUWEF
      RRR1=0.8+0.2*((taucwe/taucr1-0.8)/1.2)
      if(RRR1.le.0.8)RRR1=0.8
      if(RRR1.ge.1.)RRR1=1.
      Tcw=(TAUCWE-RRR1*TAUCR1)/TAUCR
      Tcw=MAX(.0001,Tcw)
      Thetacw=taucwe/((rhos-rhow)*g*d50)
      CA=0.015*Fsilt*(1.-pclay)*D50/A*DSTER**(-.3)*Tcw**1.5
      ca=min(ca,0.05)
c
      do 20 i=1,ns
c
c     LOOP OVER FRACTIONS
c     (sum of sand fractions and pclay is equal to 1)
c
c      ks,grain=di
      fc1i(i)=0.24*alog10(12.*hd/dsi(i))**(-2.)
      fw1ii=abw/dsi(i)
      if(fw1ii.gt.0.)fw1ii=fw1ii**(-0.19)
      fw1i(i)=exp(-6.+5.2*fw1ii)
      if(fw1i(i).gt.0.05)fw1i(i)=0.05
c
      RMUWi=0.7/dsteri(i)
         if(dsteri(i).ge.5.0)RMUWi=0.14
         if(dsteri(i).le.2.0)RMUWi=0.35
c         
c      RMUWi is efficiency factor acting on fractions
c
       taucee=0.125*alfaw*rhow*fc1i(i)*vrr*vrr
c      taucee=0.125*alfaw*rhow*fc1*vrr*vrr
       tauwee=0.25*RMUWi*fw*UBWr*UBWr*rhow
       tacwee=taucee+tauwee
c
c     d50 method for taucr
c
      fsilti=dsand/dsi(i)
      if(fsilti.le.1.)fsilti=1.
      Rlamda=(dsi(i)/d50)**0.25
      Tcwi(i)=Rlamda*((TACWEE-RRR1*TAUCR1*(dsi(i)/d50)*
     *(egfi(i)))/(TAUCR*(dsi(i)/d50)))
cB      Tcwi(i)=((TACWEE-TAUCR1*(dsi(i)/d50)*
cB     *(egfi(i)))/(TAUCR*(dsi(i)/d50)))
cC      Tcwi(i)=(TACWEE-TAUCRi(i)*egfi(i))/TAUCRi(i)      
cD      Tcwi(i)=(TACWEE-TAUCRi(i))/TAUCRi(i) 
      Tcwi(i)=MAX(.0001,Tcwi(i))
      Cai(i)=0.015*fsilti*(1.-pclay)*Dsi(i)/A*DSTERi(i)**(-.3)*
     *Tcwi(i)**1.5 
      Cai(i)=min(cai(i),0.05)
c
c     END LOOP OVER FRACTIONS
c
   20 continue
c
C     VELOCITY AND CONCENTRATION PROFILES
c
      sbx=0.
      sby=0.
      ta1som=0.
      tau1x=0.
      tau1y=0.
c
c   grid points in z direction
c
        do 206 ij=1,nn
          zz (ij)=a*(hd/a)**(float(ij-1)/float(nn-1))
  206   continue
c
c  velocities
c
      udel=0.
      udelw=0.
      uc=0.
      ucw=0.
c
c   Velocity profile in current direction UC: Logarithmic in two layers;
C
c   velocity profile in wave direction UCW;
c   Logarithmic in lower half of depth and power profile in upper half
c   (velocity curving back to zero at surface)
c
        alf1=0.5
        alf2=1.
        zaa=ra/30.
        c10=-1.+alog(hd/zaa)
        c20=alog(alf1*hd/zaa)
        c30=-alf1+alf1*alog(alf1*hd/zaa)
        if(abs(alf1-1.).lt.1.e-6.and.abs(alf2-1.).lt.1.e-6)fac1=1.
        if(alf1.lt.1.)fac1=c10/(c30+0.375*c20)
c    ur1 is velocity at mid depth in wave direction
        ur1=c20/c10* ur*fac1
      do 3005 i=1,nn
        z=zz(i)
        HULP30=-1.+ALOG(30.*HD/RA)
        UDELc=VR*ALOG(30.*DELM/RA)/HULP30
        UDELw=uR*ALOG(30.*DELM/RA)/HULP30
        IF(DELM.GT.0..and.z.lt.delm)THEN
            UC=UDELc*ALOG(30.*z/RC)/ALOG(30.*DELM/RC)
            ucw=fac1*UDELw*ALOG(30.*z/RC)/ALOG(30.*DELM/RC)
        else
           IF(z.GE.DELM)UC=VR*ALOG(30.*z/RA)/HULP30
           IF(z.GE.DELM)UCw=fac1*uR*ALOG(30.*z/RA)/HULP30
        endif
        if(z.le.rc/30.)then
          uc=0.
          ucw=0.
        endif
        uca(i)=uc
        ucwa(i)=ucw
        if(z.gt.alf1*hd)then
          ucw=ur1*(1.-((z-alf1*hd)/((alf2-alf1)*hd))**3)
        endif
        if(z.gt.alf2*hd)ucw=0.
        ucwa(i)=ucw
 3005 continue
c
c
      do 299 ii=1,200
          caf (ii)=0.
          cat (ii)=0.
          ssca(ii)=0.
          sswa(ii)=0.
  299 continue
c
c    LOOP OVER FRACTIONS
c
      do 305 is=1 ,ns
c
c    MIXING COEFFICIENTS
c
        betai(is)=1.+2.*(wsi(is)/ust)**2
        if(betai(is).ge.1.5)betai(is)=1.5
        gambr=1.
        if(hs/hd.gt.0.4)gambr=1.+((HS/hd)-0.4)**0.5
         Ds=2.*gambr*DELW
         if(DS.le.0.05)DS=0.05
         if(DS.ge.0.2)DS=0.2
        ustw=(tauw/rhow)**0.5
        Betaw=1.+2.*(wsi(is)/ustw)**2
        if(Betaw.ge.1.5)Betaw=1.5
        Betaa=1.+2.*(wsb/ust)**2
        if(betaa.ge.1.5)betaa=1.5
	Fdamp=(250/Rmob)**0.5
	if(Fdamp.ge.1.)Fdamp=1.
	if(Fdamp.le.0.1)Fdamp=0.1
	EBW=0.018*Fdamp*Betaw*gambr*DS*UBWr
        IF (TP.GE.1.) THEN
          EMAXW=0.035*gambr*HD*HS/TP 
        ELSE
          EMAXW=0.
        ENDIF
        IF(EMAXW.LE.EBW)EMAXW=EBW
        IF(EMAXW.GE.0.05)EMAXW=0.05
        EMAXC=0.25*RKAP*UST*HD*BETAi(is)
       JTAL= 4
       if(ns.gt.1)ca=cai(is)
       dym=ca/(nn*jtal)
       DXM = HD/(NN*jtal)
       DYX = DYM/DXM
C
C  COMPUTATION CONCENTRATION PROFILE DC/DY OR DC/DX
C
      C=CA
      Z=A
      ws=wsi(is)
      caf(1)=ca*rhos*psi(is)
      cat(1)=caf(1)+cat(1)
      itt=2
C
C  INTEGRATION FROM Z=A TO SURFACE
C
      Y=CA
      XEND=A
      z=a
      IT=2
      c=ca
C
  100 CONTINUE
      XOLD = XEND
      YOLD = Y
      IF(Z.LE.DS)ESW=EBW
      IF(Z.GT.DS.AND.Z.LE.0.5*HD)ESW=EBW+(EMAXW-EBW)*((Z-DS)/
     *(0.5*HD-DS))
      IF(Z.GE.0.5*HD)ESW=EMAXW
      IF(Z.GE.0.5*HD)ESC=EMAXC
      IF(Z.LT.0.5*HD)ESC=EMAXC-EMAXC*(1.-2.0*Z/HD)**2
      ES=ESW**2+ESC**2
      if(es.gt.0.)es=sqrt(es)
      fcc=0.
c
c    Derivative dc/dz
c
      IF (C.GT.1.E-9) THEN
        IF(Z.GE.A)then
c        
c         fi=dampings term; fch2=extra damping due to fine silt 
c         and clay<32 microns
c         
c     cmaxs=maximum bed concentration in case of sandy bottom (=0.65)
      cmaxs=0.65
      cmax=(d50/dsand)*cmaxs
      if(cmax.le.0.05)cmax=0.05
      if(cmax.ge.cmaxs)cmax=cmaxs
      fi=fch2*(1.0+((c/cmaxs)**0.8)-(2.0*(c/cmaxs)**0.4))
      if(fi.lt.0.01)fi=0.01
c
c   fhs=hindered settling term
c
      fhs=(1.-0.65*c/cmax)**5.0
      if(fhs.le.0.01)fhs=0.01
c
c   ffloc=flocculation term; if d<dsilt
c   salmax is limit of salinity; flocculation is fully active if sa>salmax
c
      Ffloc0=1.
      Efloc=0.
c 
      if(dsi(is).lt.dsand)Efloc=(dsand/dsi(is))-1.
      if(Efloc.ge.3.)Efloc=3.
      Fhulp=4.0+alog10(2.*c/cmax)
      if(Fhulp.le.1.)Fhulp=1.
      if(dsi(is).lt.dsand)Ffloc0=Fhulp**Efloc
      if(ffloc0.le.1.)Ffloc0=1.
      if(ffloc0.ge.10.)Ffloc0=10.
      salmax=1.
      if(sa.lt.salmax)Ffloc=(ffloc0-1)*sa/salmax+1.
      if(sa.ge.salmax)Ffloc=ffloc0
      if(sa.le.0.)Ffloc=1.
c      
      fcc=-WS*C*fhs*ffloc/(ES*fi)
        endif
      ENDIF
      YPRIME=fcc
      FF = 1./Y*YPRIME
      IF (-YPRIME .GT. DYX) THEN
c
c  Integration along c-axis
c
         Y = YOLD-DYM
         IF (Y .LT. 2./3.*YOLD) Y = 2./3.*YOLD
         XEND = XOLD+ALOG(Y/YOLD)/FF
      ELSE
c
c  Integration vertical z-axis
c
         XEND =min( XOLD+DXM,zz(itt)+1.e-6)
         Y = EXP(ALOG(YOLD)+(XEND-XOLD)*FF)
      ENDIF
      C=Y
      Z=XEND
c
c     If Tcw<0 then Tcw=0.0001 yielding roughly ca=0.2 10-6 kg/m3
c     climit=1 10-9 equivalent with 2.65 10-6 kg/m3; if c<climit 
c     then fcc=0. Computed c will be kept constant from that point upward;
c     c is little bit smaller than climit (inherent to numerical integration
c      procedure )
c
C
C  RESULTS IN ARRAYS
C
      ittt=itt
      do 207 it=itt,nn
      if( z.ge.zz(it ))then
         caf (IT)  =Y*RHOS*psi(is)
         cat (IT)  =cat (it)  +caf (it)
         ittt=it+1
         goto 1001
      ENDIF
  207 continue
 1001 continue
      itt=ittt
      if(itt.le.nn)GOTO 100
c
c   DEPTH INTEGRATION OF SUSPENDED TRANSPORT
c
      SSC=0.
      sscis=0.
      ssw=0.
      sswis=0.
      ssasym=0.
      ssasis=0.
      uz1=ucwa(1)
      do 201 i=2,nn
           dz=zz(i)-zz(i-1)
           uc=uca(i)
           uz2=ucwa(i)
c    Depth-integration of current-related transport in current dir. (ssc)
           ssc=ssc+(cat(i)*uc+cat(i-1)*uca(i-1))/2.*dz
           ssca(i)=ssc
           sscis=sscis+(caf(i)*uc+caf(i-1)*uca(i-1))/2.*dz
           z=zz(i)
c    Depth-integration of oscillating susp. transport in wave dir.(ssasym)
           if(z.le.3.*DS)then
              ssasym=ssasym+(cat(i)+cat(i-1))/2.*dz
              ssasis=ssasis+(caf(i)+caf(i-1))/2.*dz
           endif
C    Depth-integration of current-related transport in wave direction (ssw)
           torm=(uz1*cat(i-1)+uz2*cat(i))/2.*dz
           turm=(uz1*caf(i-1)+uz2*caf(i))/2.*dz
           ssw=ssw+torm
           sswa(i)=ssw
           sswis=sswis+turm
           uz1=uz2
  201 continue
c
c   SUMMATION OF CURRENT-RELATED AND WAVE-RELATED 
c   TRANSPORT IN WAVE DIRECTION
c
      sswasym=faktor*ssasym
      ssw=ssw+faktor*ssasym
      sswis=sswis+faktor*ssasis
c
c   ssw is pos. in wave direction and neg. against wave dir.
c   ssasym is always pos. (in wave dir.)
c
c   BED LOAD TRANSPORT (instantaneous and averaging)
c
c      vrdelm=vr*alog(30.*delm/ra)/(-1.+alog(30.*hd/ra))
c      urdelm=ur*alog(30.*delm/ra)/(-1.+alog(30.*hd/ra))*fac1
       VRa=UDELc*ALOG(30.*a/RC)/ALOG(30.*DELM/RC)
       URa=fac1*UDELw*ALOG(30.*a/RC)/ALOG(30.*DELM/RC)      
      IF(DELM.LE.RA/30.)THEN
        VRa=0.
        URa=0.
      endif
c      vrdlmr=(vrdelm**2+urdelm**2+2.*vrdelm*urdelm*cos(phi))**0.5
       vrar=(VRa**2+URa**2+2.*VRa*URa*cos(phi))**0.5
c  vrar is absolute value of VRa and URa
      ubtot=ub+URa
      rmfor=(ubwfor+ubtot)**2/(del*g*d50)
      rmback=(-ubwback+ubtot)**2/(del*g*d50)
      ntime=201
      dtt=tp1/(ntime)
      ubwf=ubwfor
      ubwb=ubwback
      tfor=0.
      if(abw.gt.0.)tfor=ubwback/(ubwfor+ubwback)*tp1
      tback=tp1-tfor
      profact=((-1.+alog(30.*hd/rc))/alog(30.*a/rc))**2
      acw1=abs(vrr)/(abs(ubw)+abs(vrr))
C      acw1=abs(vrar)/(abs(ubw)+abs(vrar))
      acw=acw1**1
      sbxis=0.
      sbyis=0.
      ta1xis=0.
      ta1yis=0.
      nnn=0
c      
c      ks,grain=di 
      fc11=0.25*fc1i(is)*profact
      fcw1=acw*fc11+(1.-acw)*fw1i(is)
c
c      fc11=0.25*fc1*profact
c      fcw1=acw*fc11+(1.-acw)*fw1
c
c     fc11 can also be represented as 2(Kappa/ln(30(a/d90)))**2
c     which can bed derived by assuming a log profile
c
  150 continue
       if(ns.eq.1)then
         fc11=0.25*fc1*profact
         fcw1=acw*fc11+(1.-acw)*fw1
       endif
      time=nnn*dtt
      udt=0.
      Pangle=0.
      plead1=cos(Pangle/180.*pi)
      plead2=sin(Pangle/180.*pi)
c According to Nielsen the phase lead angle is: Pangle=40 degrees
c Phase lead angle (Pangle)=0 yields no effect
c
      if(abw.gt.0.)then
         if(time.lt.tfor)then
         udt=ubwfor*sin(pi*time/tfor)
         udt2=ubwfor*sin(pi*(time+dtt)/tfor)
         udt1=ubwfor*sin(pi*(time-dtt)/tfor)
         dudt=Tp1/(2.*pi)*(udt2-udt1)/(2.*dtt)
         udt=plead1*udt+dudt*plead2
      else
         udt=-ubwback*sin(pi*(time-tfor)/tback)
         udt2=-ubwback*sin(pi*(time+dtt-tfor)/tback)
         udt1=-ubwback*sin(pi*(time-dtt-tfor)/tback)
         dudt=Tp1/(2.*pi)*(udt2-udt1)/(2.*dtt)
         udt=plead1*udt+dudt*plead2
      endif
      endif
      udtx=udt*cos(phi)
      udty=udt*sin(phi)
      ubtotx=ubtot*cos(phi)
      ubtoty=ubtot*sin(phi)
c  ubtot= current velocity near bed in wave direction;
c  ubtot is pos. in wave dir. and neg. against wave dir.
c  x-direction in current direction
c  y-direction normal to current direction
c  wave direction under angle phi to current direction
      uxt=vra+udtx+ubtotx
      uyt=udty+ubtoty
      utvec=(uxt**2 +uyt**2 )
      if(utvec.gt.0.)utvec=sqrt(utvec)
      BSLS=(tanbx*UXT/abs(UTVEC))+(tanby*UYT/abs(UTVEC))
      BSLN=(tanbx*UYT/abs(UTVEC))+(tanby*UXT/abs(UTVEC))
      fsl1=1./(1.-bsls/tanif)
C     fsl1=Bagnold factor; can be better applied after time-averaging of bed load (see below fsl3)
C     BSLS and BSLN are positive for downsloping beds
C     fsl1=1./(1.+bsls/tanif)if BSLS is defined to be negative for downsloping bed
      angleB=atan(BSLS)
      angleG=atan(BSLN)
      angleP=atan(tanif) 
      fsl2=(1-angleB/angleP)**0.75*(1-angleG/angleP)**0.37
c      fsl2=sin(atan(tanif)+atan(bsls))/sin(atan(tanif))
c     BSLS is the tangens of the slope in direction of velocity vecor (s-direction)
      ta1som=ta1som+0.5*rhow*fcw1*utvec*utvec
      tau1t=0.5*rhow*fcw1*utvec*utvec
c  d50 or di method for taucr
      taucr2=taucr1*fsl2
      RRR2=0.8+0.2*((tau1t/taucr1-0.8)/1.2)
      if(RRR2.le.0.8)RRR2=0.8
      if(RRR2.ge.1.)RRR2=1.
      Rlamda=(dsi(is)/d50)**0.25
      TT=Rlamda*((tau1t-RRR2*taucr2*(dsi(is)/d50)*egfi(is))/
     *(taucr*(dsi(is)/d50)))
cB      TT=(tau1t-taucr2*(dsi(is)/d50)*egfi(is))/
cB     *(taucr*(dsi(is)/d50))
cC      TT=(tau1t-taucri(is)*egfi(is))/taucri(is)
cD      TT=(tau1t-taucri(is))/taucri(is)
      TT=max(0.0001,TT)
      uster1t=(tau1t/rhow)**0.5
      fsilti=dsand/dsi(is)
      if(fsilti.le.1.)fsilti=1.
      sbt=0.5*Fsilti*(1.-pclay)*fsl1*dsi(is)*rhos*uster1t*TT**1.0/
     *(dsteri(is)**0.3)
c
c   bed l. tr. for rivers
c   sh=((rhos-rhow)/rhow*g)**0.5
c   if(TT.le.3.)then
c   sbt=0.053*sh*rhos*(dsi(is))**1.5*TT**2.1/(dsteri(is)**0.3)
c   else
c   sbt=0.1*sh*rhos*(dsi(is))**1.5*TT**1.5/(dsteri(is)**0.3)
c  endif
c
      sbxis=sbxis+uxt/utvec*sbt*psi(is)
      sbyis=sbyis+uyt/utvec*sbt*psi(is)
      ta1xis=ta1xis+uxt/utvec*tau1t*psi(is)
      ta1yis=ta1yis+uyt/utvec*tau1t*psi(is)
      nnn=nnn+1
      if(nnn.le.ntime)goto 150
      ta1xis=ta1xis/(ntime-1)
      ta1yis=ta1yis/(ntime-1)
      tau1x=tau1x+ta1xis
      tau1y=tau1y+ta1yis
      ta1net=(tau1x**2+tau1y**2)
      if(ta1net.gt.0.)ta1net=sqrt(ta1net)
      phi1t=(180./pi)*atan2(tau1y,tau1x)
      sbxis=sbxis/(ntime-1)
      sbx=sbx+sbxis
      sbyis=sbyis/(ntime-1)
      sby=sby+sbyis
c
c   SUSPENDED LOAD TRANSPORT VECTORS
c
      ssx=ssw*cos(phi)+ssc
      ssxis=sswis*cos(phi)+sscis
      ssy=ssw*sin(phi)
      ssyis=sswis*sin(phi)
c     ssx is pos. in current direction (which is pos. x-direction)
      ssvec=sqrt(ssx**2 +ssy**2 )
      ssvis=sqrt(ssxis**2 +ssyis**2 )
      phis1=(180./pi)*atan2(ssy,ssx)
      phis2=(180./pi)*phi-phis1
c
c   BED LOADTRANSPORT VECTORS
c
      sbvec=sqrt(sbx**2 +sby**2 )
      sbvis=sqrt(sbxis**2 +sbyis**2 )
c      fsl3=1.
c      if(abs(sbvec).gt.0.)then
c      tanb=tanbx*sbx/abs(sbx)+tanby*sby/abs(sby)
c      fsl3=1./(1.+1.*tanb/tanif)**1.
c      if(fsl3.gt.2.)fsl3=2.
c      if(fsl3.lt.0.5)fsl3=0.5
c      sbvec=sbvec*fsl3
c      sbvis=sbvis*fsl3
c      endif
      sbc=sbx-sby/tan(phi)
      sbw=sby/sin(phi)
      phib1=0.
      if(.not.(abs(sby).lt.1.e-6.and.abs(sbx).lt.1.e-6))
     *phib1=(180./pi)*atan2(sby,sbx)
      phib2=(180./pi)*phi-phib1
c
c   TOTAL LOAD TRANSPORT VECTORS
c
      stx=ssx+sbx
      stxis=ssxis+sbxis
      sty=ssy+sby
      styis=ssyis+sbyis
      stvec=sqrt(stx**2 +sty**2 )
      stvis=sqrt(stxis**2 +styis**2 )
      phit1=(180./pi)*atan2(sty,stx)
      phit2=(180./pi)*phi-phit1
      stc=stx-sty/tan(phi)
      stw=sty/sin(phi)
c
c   BED LOAD TRANSPORT AND SUSPENDED TR. BASED ON APPROXIMATION FORMULAS
C   (activate by removing comments c)
c
c        ZZC=wsb/(betaa*0.4*ust)+2.5*(wsb/ust)**0.8*(ca/0.65)**0.4
c		if(zzc.ge.1.19.and.zzc.le.1.20)zzc=1.19
c		if(zzc.ge.1.20.and.zzc.le.1.21)zzc=1.21
c        coef11=(hd/5.)**0.6
c		WSBW=wsb
c        if(wsbw.le.0.03)wsbw=0.03
c		ZZW=4.*coef11*(wsbw*TP1/HS)**0.8
c		if(zzw.ge.1.19.and.zzw.le.1.20)zzw=1.19
c		if(zzw.ge.1.20.and.zzw.le.1.21)zzw=1.21
c		aa=a/hd
c		FFCC=((aa)**ZZC-(aa)**1.2)/((1.2-ZZC)*(1.-(aa))**ZZC)
c        FFWW=((aa)**ZZW-(aa)**1.2)/((1.2-ZZW)*(1.-(aa))**ZZW)
c        SSCW=(FFCC+FFWW)*vrr*hd*ca*rhos
c		Veff=(vrr**2+UBWFOR**2)**0.5
c		if(veff.le.umcr)veff=umcr
c		RM2=(Veff-UMCR)**2/((rhos/rhow-1.)*9*d50)
c		RM1=(Veff)**2/((rhos/rhow-1.)*9*d50)
c		RLTT=0.007*rhos*d50*RM2
c		sbform=0.006*rhos*wsb*d50*RM1**0.5*RM2**0.7
C
c       End of Approximation formulas
c
c
c
c   BED FORMS
c
      fr=vr/sqrt(g*hd)
      if(fr.gt.1.)fr=1.
c
c
c     dd1,rrl1; dd5,rrl5; dd9,rrl9   =ripples
c     dd2,rrl2; dd6,rrl6; dd10,rrl10 =mega-ripples
c     dd3,rrl3; dd7,rrl7; dd11,rrl11 =dunes
c     dd4,rrl4; dd8,rrl8; dd12,rrl12 =sand waves
c      
c   Bed forms in rivers (small waves are assumed to have no effect)
c
c     ripples
      if(dster.lt.10.0.and.Tcw.lt.25.0)then
        dd1=100.*d50
        rrl1=750.*d50
      else
      dd1=0.
      rrl1=0.
      endif
c     mega-ripples
      if(dster.lt.10.0.and.Tcw.ge.1.0
     *.and.Tcw.lt.10.0)then
        dd2=0.02*hd*(10.-Tcw)*(1.-exp(-0.1*Tcw))
        rrl2=0.5*hd
      else
      dd2=0.
      rrl2=0.
      endif
c     dunes
      if(Tcw.ge.1.0.and.Tcw.lt.25.0)then
        dd3=0.11*hd*(d50/hd)**0.3*(25.-Tcw)*(1.-exp(-0.5*Tcw))
        rrl3=7.3*hd
      else
      dd3=0.
      rrl3=0.
      endif
c     sand waves
      if(Tcw.ge.15.0.and.Fr.lt.0.8.and.
     *hd.ge.1.0)then
        dd4=0.15*hd*(1.-fr**2)*(1.-exp(-0.5*(Tcw-15.)))
        rrl4=10.*hd
      else
      dd4=0.
      rrl4=0.
      endif
c
c   Bed forms in estuaries (small waves are assumed to have no effect)
c
c     ripples
      if(dster.lt.10.0.and.Tcw.lt.25.0)then
        dd5=100.*d50
        rrl5=750.*d50
      else
      dd5=0.
      rrl5=0.
      endif
c     mega-ripples
      if(dster.lt.10..and.Tcw.ge.1.0
     *.and.Tcw.lt.10.0)then
        dd6=0.02*hd*(10.-Tcw)*(1.-exp(-0.1*Tcw))
        rrl6=0.5*hd 
      else
      dd6=0.
      rrl6=0.
      endif 
c     dunes
      if(Tcw.ge.1.0.and.Tcw.lt.25.0.and.
     *hd.ge.1.0)then 
        dd7=0.05*hd
        rrl7=2.*hd
        else
        dd7=0.
        rrl7=0.
      endif
c    sand waves
      if(Tcw.ge.15.0.and.FR.lt.0.8.and.
     *hd.ge.1.0)then
        dd8=0.05*hd
        rrl8=3.*hd
        else
        dd8=0.
        rrl8=0.
      endif
C
C   Bed forms in coastal seas
C
C    ripples
      if(hs.ge.0.01.and.rmob.lt.10.0)then
        dd9=0.22*abw
        rrl9=5.6*dd9
      endif
      if(hs.ge.0.01.and.rmob.gt.10.0.and.rmob.lt.250.0)then
        dd9=2.8e-13*(250.-rmob)**5.*abw
        rrl9=(1./(2.e-7*(250.-rmob)**2.5))*dd9
      endif
      if(hs.ge.0.01.and.rmob.ge.250.0)then
        dd9=0.
        rrl9=0.
      endif
c    mega-ripples
      if(hs.ge.0.01.and.rmob.lt.550.0.and.vr.ge.0.3.and.
     *hd.ge.1.0)then
        dd10=0.02*hd
        rrl10=0.5*hd
        else
        dd10=0.
        rrl10=0.
      endif
c    dunes (dd11;rrl11; no dunes in coastal seas)
      if(hs.ge.0.01.and.rmob.gt.0..and.vr.ge.0.3.and.
     *hd.ge.1.0)then
      dd11=0.
      rrl11=0.
      endif
c    sand waves
      if(hs.gt.0.01.and.vr.ge.0.5.and.hd.ge.10.0)then
        dd12=0.1*hd
        rrl12=10.*hd
        else
        dd12=0.
        rrl12=0.
      endif
C
c   RESULTS OUTPUT TO FILE TRANSPOR.OUT
C
      if(is.eq.1)then
      write(20,'(A)')CHAR(12)
      write(20,'('' PHYSICAL PARAMETERS :'',/)')
      write(20,'('' L     = WAVE LENGTH                      [  M   ] ''
     *,E10.4)')RLS
      write(20,'('' D*    = DIMENSIONLESS PART. PAR (FOR D50)[   -  ] ''
     *,E10.4)')DSTER
      write(20,'('' D10   = 10 % PARTICLE PARAMETER          [   -  ] ''
     *,E10.4)')D10
      write(20,'('' D50   = 50 % PARTICLE PARAMETER          [   -  ] ''
     *,E10.4)')D50
      write(20,'('' D90   = 90 % PARTICLE PARAMETER          [   -  ] ''
     *,E10.4)')D90
      write(20,'('' DM    = MEAN PARTICLE PARAMETER          [   -  ] ''
     *,E10.4)')DM
      write(20,'('' DSUS  = SUSP. PAR.SIZE (based on D50)    [   -  ] ''
     *,E10.4)')DSUS
      write(20,'('' TR    = RELATIVE WAVE PERIOD             [  S   ] ''
     *,E10.4)')TP1
      write(20,'('' UBW   = PEAK ORBITAL VELOCITY            [ M/S  ] ''
     *,E10.4)')UBW
      write(20,'('' UBWF  = PEAK ORBITAL VELOCITY FORWARD    [ M/S  ] ''
     *,E10.4)')UBWFOR
      write(20,'('' UBWB  = PEAK ORBITAL VELOCITY BACKWARD   [ M/S  ] ''
     *,E10.4)')UBWBACK
      write(20,'('' UBWr   = Repr. PEAK ORBITAL VELOCITY     [ M/S  ] ''
     *,E10.4)')UBWr
      write(20,'('' ASYM  = ASYMMETRY FACTOR PEAK ORB. VEL.  [  -   ] ''
     *,E10.4)')ASYM
      write(20,'('' ABW   = PEAK ORBITAL EXCURSION AT BED    [  M   ] ''
     *,E10.4)')ABW
      write(20,'('' DELW  = THICKNESS WAVE BOUNDARY LAYER    [  M   ] ''
     *,E10.4)')DELW
      write(20,'('' DELM  = THICKNESS WAVE MIXING LAYER      [  M   ] ''
     *,E10.4)')DELM
      write(20,'('' DS    = THICKNESS SEDIMENT MIXING LAYER  [  M   ] ''
     *,E10.4)')DS
      write(20,'('' EBW   = NEAR BED MIXING COEFFICIENT      [ M2/S ] ''
     *,E10.4)')EBW
      write(20,'('' EMAXW = MIXING COEFFICIENT AT MID DEPTH  [ M2/S ] ''
     *,E10.4)')EMAXW
      write(20,'('' BETAW = COEFFICIENT related to mixing    [ M2/S ] ''
     *,E10.4)')BETAW
      write(20,'('' TAUW  = WAVE-RELATED BED-SHEAR STRESS    [ N/M2 ] ''
     *,E10.4)')TAUW
      write(20,'('' TAUC  = CURRENT-RELATED BED-SHEAR STRESS [ N/M2 ] ''
     *,E10.4)')TAUC
      write(20,'('' TAUCA = C-REL. BED-SHEAR STRESS using RA [ N/M2 ] ''
     *,E10.4)')TAUCA
      write(20,'('' TAUCEF= EFFECTIVE BED-SHEAR STRESS C     [ N/M2 ] ''
     *,E10.4)')TAUCEF
      write(20,'('' TAUWEF= EFFECTIVE BED-SHEAR STRESS W     [ N/M2 ] ''
     *,E10.4)')TAUWEF
      write(20,'('' TAUCWE= EFFECTIVE BED-SHEAR STRESS C+W   [ N/M2 ] ''
     *,E10.4)')TAUCWE
      write(20,'('' FW    = WAVE-RELATED FRICTION COEFFICIENT[  -   ] ''
     *,E10.4)')FW
      write(20,'('' FW1   = WAVE-RELATED GRAIN FRIC. COEFF.  [  -   ] ''
     *,E10.4)')FW1
      write(20,'('' FC    = CURR-RELATED FRICTION COEFFICIENT[  -   ] ''
     *,E10.4)')FC
      write(20,'('' FC1   = CURR-RELATED GRAIN FRIC.COEFF.   [  -   ] ''
     *,E10.4)')FC1
      write(20,'('' FC11   = Mod. CURR-REL.GRAIN FRIC.COEFF. [  -   ] ''
     *,E10.4)')FC11      
      write(20,'('' FCW1   = CURRENT-Waves GRAIN FRIC.COEFF. [  -   ] ''
     *,E10.4)')FCW1       
      write(20,'('' PROFACT= COEFF. RELATED TO VEL. PROF.    [  -   ] ''
     *,E10.4)')Profact 
      write(20,'('' C     = CHEZY COEFFICIENT                [M0.5/S] ''
     *,E10.4)')CC
      write(20,'('' C1    = CHEZY GRAIN COEFFICIENT          [M0.5/S] ''
     *,E10.4)')CC1
      write(20,'('' MUC   = Efficiency factor current        [  -   ] ''
     *,E10.4)')RMUC
      write(20,'('' MUW   = Efficiency factor waves          [  -   ] ''
     *,E10.4)')RMUW
      write(20,'('' RCr   = CURRENT-REL. ROUGHNESS ripples   [  M   ] ''
     *,E10.4)')RCr
      write(20,'('' RCmr  = CURRENT-REL. ROUGHNESS mega-rip. [  M   ] ''
     *,E10.4)')RCmr
      write(20,'('' RCd   = CURRENT-REL. ROUGHNESS dunes     [  M   ] ''
     *,E10.4)')RCd
      write(20,'('' RWr   = WAVE-RELATED ROUGHNESS ripples   [  M   ] ''
     *,E10.4)')Rwr
      write(20,'('' RC    = CURRENT-RELATED ROUGHNESS total  [  M   ] ''
     *,E10.4)')RC
      write(20,'('' RW    = WAVE-RELATED ROUGHNESS total     [  M   ] ''
     *,E10.4)')RW
      write(20,'('' RA    = APPARENT ROUGHNESS               [  M   ] ''
     *,E10.4)')RA
      write(20,'('' ALFAW = WAVE-CURRENT COEFFICIENT         [  -   ] ''
     *,E10.4)')ALFAW
      write(20,'('' RHOW  = FLUID DENSITY                    [KG/M3 ] ''
     *,E10.4)')RHOW
      write(20,'('' RHOS  = DENSITY SEDIMENT MATERIAL        [KG/M3 ] ''
     *,E10.4)')RHOS
      write(20,'('' WS    = FALL VEL.SUS (based on Dsus)     [ M/S  ] ''
     *,E10.4)')WSS
      write(20,'('' WSB   = FALL VEL.BED MAT. (based on D50) [ M/S  ] ''
     *,E10.4)')WSB
      write(20,'('' TAUCR = CRIT. BED-SH. STRESS (excl. mud) [ N/M2 ] ''
     *,E10.4)')TAUCR      
      write(20,'('' TAUCR1= CRIT. BED-SH. STRESS (incl. mud) [ N/M2 ] ''
     *,E10.4)')TAUCR1
      write(20,'('' TAUCR2= CRIT. BED-SH. STRESS (inc.slope) [ N/M2 ] ''
     *,E10.4)')TAUCR2
      write(20,'('' UCR   = CRITICAL DEPTH-AVERAGED VELOCITY [ M/S  ] ''
     *,E10.4)')UMCR
      write(20,'('' UBWCR = CRITICAL PEAK ORBITAL VELOCITY   [ M/S  ] ''
     *,E10.4)')UBWCR
      write(20,'('' MUC   = C-RELATED EFFICIENCY FACTOR      [  -   ] ''
     *,E10.4)')RMUC
      write(20,'('' MUW   = W-RELATED EFF.FAC. CONCENTRATION [  -   ] ''
     *,E10.4)')RMUW
      write(20,'('' Tcw   = BED-SHEAR STRESS PAR.CONCENTR.   [  -   ] ''
     *,E10.4)')Tcw
      write(20,'('' Tc    = BED-SHEAR STRESS PAR.BED LOAD TR [  -   ] ''
     *,E10.4)')Tc
      write(20,'('' RMOB  = MOBILITY NUMBER for roughness    [  -   ] ''
     *,E10.4)')RMOB
      write(20,'('' MFOR  = MOBILITY NUMBER FORWARD          [  -   ] ''
     *,E10.4)')RMFOR
      write(20,'('' MBACK = MOBILITY NUMBER BACKWARD         [  -   ] ''
     *,E10.4)')RMBACK
      write(20,'('' UR    = RETURN VELOCITY IN WAVE DIR.      [ M/S ] ''
     *,E10.4)')UR
      write(20,'('' UB    = NEAR-BED VELOCITY IN WAVE DIR.    [ M/S ] ''
     *,E10.4)')UB
      write(20,'('' UDELc=VEL. AT EDGE MIXING LAYER,CURR DIR  [ M/S ] ''
     *,E10.4)')UDELc
      write(20,'('' UDELW=VEL. AT EDGE MIXING LAYER, WAVE DIR [ M/S ] ''
     *,E10.4)')UDELw      
      write(20,'('' VRa= VEL. AT EDGE BED LOAD LAYER,CURR DIR [ M/S ] ''
     *,E10.4)')Vra
      write(20,'('' URa=VEL. AT EDGE BED LOAD LAYER, WAVE DIR [ M/S ] ''
     *,E10.4)')URa
      write(20,'('' UBTOT = UB+URa= TOTAL VEL. AT EDGE B.L.L  [ M/S ] ''
     *,E10.4)')UBTOT
      endif
      if(ns.gt.1)then
      write(20,'(///)')
      write(20,'(''FRACTION '',i3,'' d(m)   = '',e10.4)')is,dsi(is)
      write(20,'(''FRACTION '',i3,'' ws(m/s)= '',e10.4)')is,wsi(is)
      write(20,'(''   BED LOAD TRANSPORT VECTOR            (KG/SM)  =''
     *,E10.5)')SBVis
      write(20,'(''   SUSPENDED LOAD TRANSPORT VECTOR      (KG/SM)  =''
     *,E10.5)')SSVis
      write(20,'(''   TOTAL LOAD TRANSPORT VECTOR          (KG/SM)  =''
     *,E10.5)')STVis
      endif
      if(is.eq.ns)then
      write(20,'(///)')
      write(20,'(''1. BED LOAD TRANSPORT (all fractions) '')')
      write(20,'(/)')
      write(20,'(''   NET GRAIN BED SHEAR STRESS VECTOR    (N/M2)   =''
     *,E10.4)')TA1NET
      write(20,'(''   ANGLE BETWEEN CURRENT DIR. AND STRESS VECTOR  =''
     *,E10.4)')PHI1T
      write(20,'(''   BED LOAD TRANSPORT VECTOR            (KG/SM)  =''
     *,E10.4)')SBVEC
      write(20,'(''   ANGLE BETWEEN CURRENT DIR. AND B.L.TR. VECTOR =''
     *,E10.4)')PHIB1
      write(20,'(''   ANGLE BETWEEN B.L.TR.VECTOR AND WAVE DIRECTION=''
     *,E10.4)')PHIB2
      write(20,'('' ( POS. angle= anti-clockwise, NEG.=clockwise) '')')
      write(20,'(''   BED L. TRANSP.COMPONENT IN CURR. DIR.(KG/SM)  =''
     *,E10.4)')SBC
      write(20,'('' ( POS.= in cur. dir.; Neg.= against cur.dir.) '')')
      write(20,'(''   BED L. TRANSP.COMPONENT IN WAVE DIR. (KG/SM)  =''
     *,E10.4)')SBW
      write(20,'('' ( POS.= in wave dir; Neg.= against wave dir.) '')')
      endif
      if(is.eq.ns)then
      write(20,'(//)')
      write(20,'(''2. SUSPENDED LOAD TRANSPORT (all fractions)'')')
      write(20,'(/)')
      write(20,'(''   SUSPENDED LOAD TRANSPORT VECTOR      (KG/SM)  =''
     *,E10.4)')SSVEC
      write(20,'(''   ANGLE BETWEEN CURRENT DIR. AND S.L.TR. VECTOR =''
     *,E10.4)')PHIS1
      write(20,'(''   ANGLE BETWEEN S.L.TR.VECTOR AND WAVE DIRECTION=''
     *,E10.4)')PHIS2
      write(20,'('' ( POS. angle=anti-clockwise, NEG.=clockwise) '')')
      write(20,'(''   SUSP. L. TR. COMPONENT IN CURR. DIR. (KG/SM)  =''
     *,E10.4)')SSC
      write(20,'('' ( POS.= in cur. dir.; Neg.= against cur.dir.) '')')
      write(20,'(''   SUSP. L. TR. IN WAVE DIR.incl. asym.tr.(KG/SM)=''
     *,E10.4)')SSW
      write(20,'('' ( POS.= in wave dir; Neg.= against wave dir.) '')')
      write(20,'(''   SUSP. L. TR. IN WAVE DIR due to asymm  (KG/SM)=''
     *,E10.4)')SSWasym
      write(20,'('' ( POS.= in wave dir; Neg.= against wave dir.) '')')
      endif
      if(is.eq.ns)then
      write(20,'(//)')
      write(20,'(''3. TOTAL LOAD TRANSPORT (all fractions)'')')
      write(20,'(/)')
      write(20,'(''   TOTAL LOAD TRANSPORT VECTOR           (KG/SM) =''
     *,E10.4)')STVEC
      write(20,'(''   ANGLE BETWEEN CURRENT DIR. AND T.L.TR.VECTOR  =''
     *,E10.4)')PHIT1
      write(20,'(''   ANGLE BETWEEN T.L.TR.VECTOR AND WAVE DIRECTION=''
     *,E10.4)')PHIT2
      write(20,'('' ( POS. angle= anti-clockwise, NEG.=clockwise) '')')
      write(20,'(''   TOTAL L. TR. COMPONENT IN CURRENT DIR.(KG/SM) =''
     *,E10.4)')STC
      write(20,'('' ( POS.= in cur. dir; Neg.= against cur. dir.) '')')
      write(20,'(''   TOTAL L. TR. COMPONENT IN WAVE DIR.   (KG/SM) =''
     *,E10.4)')STW
      write(20,'('' ( POS.= in wave dir; Neg.= against wave dir.) '')')
      write(20,'(/)')
      write(20,'('' ( Phi=180: against wave dir.  = in cur.dir.) '')')
      endif
      if(is.eq.ns)then
      write(20,'(////)')
      write(20,'(''BED FORM HEIGHT AND LENGTH ( IN M.)'')')
      write(20,'(1x)')
      line=' '
      line(1:10)='RIVER'
      line(15:28)='ESTUARY'
      line(29:40)='COASTAL SEA'
      write(20,'(22x,a)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')dd1
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')dd5
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')dd9
      write(20,'('' Ripple height      = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')rrl1
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')rrl5
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')rrl9
      write(20,'('' Ripple length      = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')dd2
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')dd6
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')dd10
      write(20,'('' Mega ripple height = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')rrl2
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')rrl6
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')rrl10
      write(20,'('' Mega ripple length = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')dd3
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')dd7
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')dd11
      write(20,'('' Dune height        = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')rrl3
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')rrl7
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')rrl11
      write(20,'('' Dune length        = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')dd4
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')dd8
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')dd12
      write(20,'('' Sand wave height   = '',a50)')line
      line=' '
      if(abs(type-1.0).le.0.0001)
     *write(line(1:10),'(e10.4)')rrl4
      if(abs(type-2.0).le.0.0001)
     *write(line(15:24),'(e10.4)')rrl8
      if(abs(type-3.0).le.0.0001)
     *write(line(29:38),'(e10.4)')rrl12
      write(20,'('' Sand wave length   = '',a50)')line
      endif
c
      if(is.eq.ns)then
      write(20,'(A)')CHAR(12)
      write(20,'('' PROFILES :'',//)')
      write(20,'('' HEIGHT Z    CONCENTRATION    VELOCITY     TRANSPORT
     * VELOCITY     TRANSPORT'')')
      write(20,'(''                                ( CURRENT DIRECTION)
     *  ( WAVE DIRECTION )'')')
      write(20,'(''  [ M ]        [KG/M3]         [M/S]        [KG/S/M]
     *  [M/S]       [KG/S/M]'')')
      DO 200 I=1,nn
        write(20,'(6(1X,E10.4,2x))')zz(I), cat (I   ),uca(I),
     *  ssca(I ),ucwa(I),sswa(I)
  200 CONTINUE
      endif
  305 continue
C
c END LOOP OVER FRACTIONS
C
C  RESULTS OUTPUT TO SCREEN
CC
      call SCREEN
      STOP 'NORMAL END TRANSPOR'
      END
CC
      subroutine lees(hd,vr,ur,hs,tp,phi,ns,dsi,psi,d10,d50,d90,
     *                pclay,type,fcr,te,sa)
      dimension dsi(100),psi(100)
      OPEN(20,FILE='TR2004.OUT',STATUS='UNKNOWN')
      rewind 20
      WRITE(20,'(A)')CHAR(12)
      WRITE(20,'('' INPUT :'',/)')
      WRITE(*,'('' HD   = WATER DEPTH [ M ] =                      '')')
      WRITE(20,'('' HD   = WATER DEPTH [ M ] =                     '')')
      READ (*,*)HD
      WRITE(20,*)HD
      WRITE(*,'('' VR   = MEAN VEL. IN CURRENT DIR. [ M/S ] =      '')')
      WRITE(20,'('' VR   = MEAN VEL. IN CURRENT DIR. [ M/S ] =     '')')
      READ (*,*)VR
      WRITE(20,*)VR
      WRITE(*,'('' UR   = MEAN VEL. IN WAVE DIR(-BACK) [ M/S ] =   '')')
      WRITE(20,'('' UR   = MEAN VEL. IN WAVE DIR(-BACK) [ M/S ] =  '')')
      READ (*,*)UR
      WRITE(20,*)UR
      WRITE(*,'('' HS   = SIGNIFICANT WAVE HEIGHT [ M ] =          '')')
      WRITE(20,'('' HS   = SIGNIFICANT WAVE HEIGHT [ M ] =         '')')
      READ (*,*)HS
      WRITE(20,*)HS
      WRITE(*,'('' TP   = PEAK WAVE PERIOD        [ S ] =          '')')
      WRITE(20,'('' TP   = PEAK WAVE PERIOD        [ S ] =         '')')
      READ (*,*)TP
      WRITE(20,*)TP
      WRITE(*,'('' PHI  = ANGLE CURRENT AND WAVES 0-360 [ DEG ]    '')')
      WRITE(20,'('' PHI  = ANGLE CURRENT AND WAVES 0-360 [ DEG ]   '')')
      READ (*,*)PHI
      WRITE(20,*)PHI
      WRITE(*,'('' NS= NUMBER OF SAND FRACTIONS             =      '')')
      WRITE(20,'('' NS= NUMBER OF SAND FRACTIONS             =     '')')
      READ (*,*)NS
      WRITE(20,*)NS
      IF(NS.EQ.1)THEN
      WRITE(*,'('' D10  = 10 %   PARTICLE SIZE OF BED [ M ] =      '')')
      WRITE(20,'('' D10  = 10 %   PARTICLE SIZE OF BED [ M ] =     '')')
      READ (*,*)D10
      WRITE(20,*)D10
      WRITE(*,'('' D50  = MEDIAN PARTICLE SIZE OF BED [ M ] =      '')')
      WRITE(20,'('' D50  = MEDIAN PARTICLE SIZE OF BED [ M ] =     '')')
      READ (*,*)D50
      WRITE(20,*)D50
      WRITE(*,'('' D90  = 90 0/0 PARTICLE SIZE OF BED [ M ] =      '')')
      WRITE(20,'('' D90  = 90 0/0 PARTICLE SIZE OF BED [ M ] =     '')')
      READ (*,*)D90
      WRITE(20,*)D90
      ELSE
      WRITE(*,'('' Diameter DSi [M],Fraction PSi;SUM PSi+PCLAY=1   '')')
      WRITE(20,'('' Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1  '')')
      DO 10 I=1,NS
      READ (*,*)DSI(I),PSI(I)
      WRITE(20,*)DSI(I),PSI(I)
   10 CONTINUE
      ENDIF
      WRITE(*,'('' PCLAY = FRACTION OF CLAY (0-8 mu)IN BED=        '')')
      WRITE(20,'('' PCLAY = FRACTION OF CLAY (0-8 mu)IN BED=       '')')
      READ (*,*)PCLAY
      WRITE(20,*)PCLAY
      WRITE(*,'('' TYPE OF  ROUGHNESS (RIVER=1; ESTUARY=2; SEA=3)  '')')
      WRITE(20,'('' TYPE OF  ROUGHNESS (RIVER=1; ESTUARY=2; SEA=3) '')')
      READ (*,*)TYPE
      WRITE(20,*)TYPE
      WRITE(*,'('' FCR= CORR.FACTOR CRIT.BED SH. ST. [default=1] = '')')
      WRITE(20,'('' FCR= CORR.FACTOR CRIT. BED SH. ST.[default=1]= '')')
      READ (*,*)FCR
      WRITE(20,*)FCR
      WRITE(*,'('' TE   = WATER TEMPERATURE [ CELSIUS ]  =         '')')
      WRITE(20,'('' TE   = WATER TEMPERATURE [ CELSIUS ] =         '')')
      READ (*,*)TE
      WRITE(20,*)TE
      WRITE(*,'('' SA   = SALINITY OF FLUID [ PROMILLE ] =         '')')
      WRITE(20,'('' SA   = SALINITY OF FLUID [ PROMILLE ] =        '')')
      READ (*,*)SA
      WRITE(20,*)SA
      end
CC
CC
      subroutine init(hd,hs,ur,tp,phi,nn,tanif,g,pi,cl,rhow,rhos,rnu,
     *                del,dsh,d50h,wsi,wsb,rkap,dster,dsterm,
     *                dsteri,d50,dsi,dm,ns,te,dshi,sa,tanbx,tanby)
      dimension wsi(*),dsi(*),dsteri(*),dshi(*)
      if(abs(hs).lt.1.e-6)then
        ur=0.
        ub=0.
      endif
      if(abs(hs).lt.1.e-6.and.abs(tp).lt.1.e-6)tp=7.
      if(tp.ge.0..and.tp.lt.1.)tp=1.
      if(Hs.eq.0..and.phi.eq.0.)phi=90.
      if(abs(hs).lt.1.e-6)hs=hd/5000.
      hs=max(hs,.001)
      if(abs(phi).lt.1.e-6)phi=0.000001
      if(abs(phi-180.).lt.1.e-6)phi=179.99999
      if(abs(phi-360.).lt.1.e-6)phi=359.99999
      NN     = 50
      G      = 9.81
      PI     = 4.*ATAN(1.)
      phi    = phi/180.*pi
c
      dclay=0.000008
      dsilt=0.000032
      dsand=0.000062
      dgravel=0.002
C
C     Tanbx= tangens of bed slope in current direction 
C      (slope is pos. if velocity is upsloping, bed level to datum 
C       increases with positive x-coordinate; 
C       slope is negative if velocity is downsloping))
C
C     Tanby= tangens of bed slope normal to current direction
C  
      tanbx=0.
      tanby=0.
      TANIF=0.6
c     tanbx and tanby are tangens values of bed slopes (positive for downsloping)
c     TANIF=tangens of angle of repose
      cl=(sa-0.03)/1.805
      rhow=1000.+1.455*cl-0.0065*(te-4.+0.4*cl)**2
      rhos=2650.
      rnu=(4.e-5)/(20.+te)
      DEL=(RHOS-RHOW)/RHOW
      d50h=0.01*g*del*d50**3./rnu/rnu
      if(d50.le.1.5*dsand)wsb=(del*g*d50*d50)/(18.*rnu)
      if(d50.gt.1.5*dsand.and.d50.lt.0.5*dgravel)
     * wsb=(10.*rnu/d50)*((1.+d50h)**0.5-1.)
      if(d50.ge.0.5*dgravel)wsb=1.1*(del*g*d50)**0.5
      do 10 i=1,ns
         if(ns.gt.1)dss=dsi(i)
         if(dss.le.0.5*dsilt)dss=0.5*dsilt
         dsh=0.01*g*del*dss**3./rnu/rnu
         if(dss.lt.1.5*dsand)ws=(del*g*dss*dss)/(18.*rnu)
         if(dss.ge.1.5*dsand.and.dss.lt.0.5*dgravel)
     *   ws=(10.*rnu/dss)*((1.+dsh)**0.5-1.)
         if(dss.ge.0.5*dgravel)ws=1.1*(del*g*dss)**0.5
         DSTERi(i)=Dss*(DEL*G/RNU**2)**(1./3.)
         wsi(i)=ws
         dshi(i)=dsh
   10 continue
      RKAP=.4
      DSTER=D50*(DEL*G/RNU**2)**(1./3.)
      DSTERm=Dm*(DEL*G/RNU**2)**(1./3.)
      end
C
      subroutine calc(dsi,psi,d10,d50,d90,dm,egfi,pclay,ns)
      dimension dsi(100),psi(100),egfi(100),hulp(100)
      dm=0.
      dclay=0.000008
      do 10 i=1,ns
         hulp(i)=0.
         dm=dm+dsi(i)*psi(i)
         do 10 j=1,i
           hulp(i)=hulp(i)+psi(j)
   10 continue
      if(abs(hulp(ns)+pclay-1.).gt.1.e-3)then
       write(20,'(//,'' som psi + pclay .ne. 1 '')')
       call SCREEN
       stop
      endif
c
c  d50
c
      index=0
      do 20 i=1,ns-1
       if(hulp(i).le.0.5.and.0.5.le.hulp(i+1))then
         index=i
         goto 30
       endif
   20 continue
   30 continue
      if(index.eq.0)stop 'd50 not found'
      d50=dsi(index)+(0.5-hulp(i))/(hulp(i+1)-hulp(i))*
     *    (dsi(index+1)-dsi(index))
c
c  d90
c
      index=0
      do 40 i=1,ns-1
       if(hulp(i).le.0.9.and.0.9.le.hulp(i+1))then
         index=i
         goto 50
       endif
   40 continue
   50 continue
      if(hulp(ns).lt.0.9)d90=1.5*dsi(ns)
      if(hulp(ns).ge.0.9)d90=dsi(index)+
     *(0.9-hulp(i))/(hulp(i+1)-hulp(i))*(dsi(index+1)-dsi(index))
c      if(index.eq.0)stop 'd90 not found'
c      d90=dsi(index)+(0.9-hulp(i))/(hulp(i+1)-hulp(i))*
c     *    (dsi(index+1)-dsi(index))
c
c  d10
c
      index=0
      do 60 i=1,ns-1
       if(hulp(i).le.0.1.and.0.1.le.hulp(i+1))then
         index=i
         goto 70
       endif
   60 continue
   70 continue
c     smallest particle size is set to 8 um
      if(hulp(1).gt.0.1)d10=dclay+0.1/hulp(1)*(dsi(1)-dclay)
      if(hulp(1).le.0.1)d10=dsi(index)+
     *(0.1-hulp(i))/(hulp(i+1)-hulp(i))*(dsi(index+1)-dsi(index))
      if(d10.le.dclay)d10=dclay
c     if(index.eq.0)stop 'd10 not found, use more fractions'
c      d10=dsi(index)+(0.1-hulp(i))/(hulp(i+1)-hulp(i))*
c     *    (dsi(index+1)-dsi(index))
c
c egfi
c
      al19=log(19.)
      do 80 i=1,ns
      egfi(i)=(al19/(al19+log(dsi(i)/d50)))**2
   80 continue
      end
C
C
      subroutine disp
      character line*79
      OPEN(20,FILE='TR2004.txt')
      itel=0
   10 read(20,'(a)',end=20)line
      itel=itel+1
      if(mod(itel,18).eq.0)then
       write(*,'(a)')' Type C to continue '
       read(*,'(a)')kar
       itel=0
      endif
      write(*,'(1x,a)')line(1:79)
      goto 10
   20 continue
      close(20)
      end
CC
      subroutine fdster(dster,taucr,taucr1,thetcr,pclay,g,d50,rhos,
     *                  rhow,FCR)
c     IF(DSTER.LE.4.)THETCR=.24/DSTER
      IF(DSTER.LE.4.)THETCR=0.115/(DSTER)**0.5
      IF(4. .LT.DSTER.AND.DSTER.LE.10.)THETCR=.14*DSTER**(-.64)
      IF(10..LT.DSTER.AND.DSTER.LE.20.)THETCR=.04*DSTER**(-.1 )
      IF(20..LT.DSTER.AND.DSTER.LE.150.)THETCR=.013*DSTER**(.29 )
      IF(DSTER.GT.150.)THETCR=.055
CC    Soulsby gives one single formula 
CC    THETCR=(0.24/DSTER)+0.055*(1.0-exp(-0.02*DSTER))
      dsand=0.000062
      dsilt=0.000032
      cmaxs=0.65
      fch1=(dsand/d50)**1.5
      cmax=(d50/dsand)*cmaxs
c     cmaxs=maximum bed concentration in case of sandy bottom (=0.65)
      if(cmax.lt.0.05)cmax=0.05
      if(cmax.gt.cmaxs)cmax=cmaxs
      fpack=cmax/cmaxs
      if(fch1.lt.1.)fch1=1.
      if(fpack.gt.1.)fpack=1.
      fclay=1.
      if(pclay.ge.0.)fclay=(1.+Pclay)**3.
cc      if(pclay.ge.0..and.d50.ge.dsand)fclay=(1.+Pclay)**3.
      if(fclay.ge.2.)fclay=2.
      TAUCR=FCR*fpack*fch1*fclay*(RHOS-RHOW)*G*D50*THETCR
      taucr1=taucr
      end
CC
      SUBROUTINE ZEROIN(X,Y,LOG,F,TOLX)
      LOGICAL LOG
      A=X
      FA=F(X)
      B=Y
      X=Y
      FB=F(X)
C INTERPOLATE
    1 C=A
      FC=FA
C EXTRAPOLATE:
    2 IF(ABS(FC).GE.ABS(FB))GOTO 19
      A=B
      FA=FB
      X=C
      B=C
      FB=FC
      C=A
      FC=FA
C END INTERCHANGE
   19 TOL=TOLX(X)
      RM=(C+B)*.5
      IF(ABS(RM-B).LE.TOL)GOTO 200
      P=(B-A)*FB
      IF(P.LT.0.)GOTO 5
      Q=FA-FB
      GOTO 6
    5 Q=FB-FA
      P=-P
    6 A=B
      FA=FB
      IF(P.GT.ABS(Q)*TOL)GOTO 8
      IF(C.LE.B)GOTO 10
      B=B+TOL
      X=B
      GOTO 11
   10 B=B-TOL
      X=B
   11 GOTO 12
    8 IF(P.GE.(RM-B)*Q)GOTO 14
      B=P/Q+B
      X=B
      GOTO 12
   14 B=RM
      X=B
   12 FB=F(X)
      IF(FC.LT.0.)GOTO 16
      IF(FB.LT.0.)GOTO 18
      GOTO 1
   18 GOTO 2
   16 IF(FB.GT.0.)GOTO 21
      GOTO 1
   21 GOTO 2
  200 Y=C
      IF(FC.LT.0.)GOTO 31
      IF(FB.GT.0.)GOTO 33
      LOG=.TRUE.
      GOTO 300
   33 LOG=.FALSE.
      GOTO 300
   31 IF(FB.LT.0.)GOTO 35
      LOG=.TRUE.
      GOTO 300
   35 LOG=.FALSE.
  300 RETURN
      END
CC
      function fwl(rls)
      common/niorez/tp,vr,phi,g,pi,hd
      fwl=(rls/tp-vr*cos(phi))**2-g*rls/2./pi*tanh(2.*pi*hd/rls)
      return
      end
CC
      function tolx(x)
      tolx=.001*abs(x)+1.e-5
      return
      end
CC
      subroutine SCREEN
      character line*79
      rewind 20
      itel=0
  300 read(20,'(a)',end=350)line
      itel=itel+1
      if(mod(itel,18).eq.0)then
      write(*,'(a)')' Type C to continue.'
      read(*,'(a)')kar
      kar=kar
      itel=0
      endif
      write(*,'(1x,a)')line(1:79)
      goto 300
  350 continue
      close(20)
      end
