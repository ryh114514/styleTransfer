
// We have imported the necessary tool classes.
// If you need to import additional packages or classes, please import here.

import java.util.Scanner;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.LinkedList;
import java.util.List;
public class Main {
    AtomicInteger num=new AtomicInteger();
    List<Integer>queue=ne LinkedList<>();
    //new 一个可重入锁对象
    
    boolean isInit=false;
    
    public void init(){
        if(isInit)
            return;
        num.set(0);
    }
    public int pop(){
        //1.检测num,如果num==0,Lock()
        //2.减少num,返回queue.moveFirst();
        //
    }
    public boolean add(int item){
        //1.检测num,如果num==10,
    }
    
}
